from __future__ import annotations

import asyncio
import ipaddress
import itertools
import json
import logging
import math
import os
import platform
import re
import shutil
import sqlite3
import time
import subprocess
import threading
from contextlib import asynccontextmanager
from importlib import resources
from pathlib import Path

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from . import context
from . import folder_picker
from . import harness as _harness
from .atomicio import atomic_write_bytes, atomic_write_json
from .gguf_meta import split_parts
from .models import MIN_LAUNCH_CTX
from . import methods_api
from . import mission as _mission_mod
from . import presets
from . import prompt as _prompt
from . import resilience as _res
from . import runtime
from . import server_ops
from . import sessions
from . import skills
from . import state as st
from . import writelock

_log = logging.getLogger(__name__)

_FALLBACK_HTML = "<!doctype html><html><body><h1>Rigma</h1></body></html>"
_HOP_HEADERS = {"host", "content-length", "transfer-encoding", "connection"}
_NO_STORE = {"Cache-Control": "no-store"}

# IMP-12: the backup document's schema version. Bump it whenever the shape of
# /api/backup changes, and restore refuses anything it does not recognise —
# applying an unknown version's fields "best effort" is how a restore silently
# half-works and the user loses the data they were trying to recover.
BACKUP_VERSION = 1

# --- who is allowed to talk to this server (AUDIT F39) -----------------------
# docs/audit-2026-09-04-full.md. rigma binds 127.0.0.1 and has no auth — a
# documented decision, made when the surface was a chat proxy. It is now ~79
# routes including arbitrary command execution, and the undocumented half was
# that nothing checked Host or Origin. Two things follow from that:
#
#   * Any page the owner visits could drive every POST that takes no request
#     body — unload, load, recalibrate (a multi-minute GPU sweep), workspace
#     open (os.startfile), the run pause/stop/restart routes — because a
#     cross-origin simple POST needs no preflight. It DOES carry an `Origin`
#     header, which is what the check below uses.
#   * DNS rebinding (the port is a fixed 11500) turns the whole surface,
#     GET included, into same-origin traffic from the attacker's page. Only the
#     Host header distinguishes that from the real UI.
#
# The app's own UI is unaffected: a same-origin GET sends no Origin, and a
# same-origin POST sends one whose authority is exactly the Host it was sent
# to. Deliberately NOT a token scheme — the goal is to stop a remote page, not
# to authenticate the single local user.


def _split_host(host: str) -> str:
    """Hostname out of a Host header, lowercased, port and brackets removed."""
    h = (host or "").strip().lower()
    if h.startswith("["):                        # [::1]:11500
        return h[1:].split("]", 1)[0]
    return h.rsplit(":", 1)[0] if h.count(":") == 1 else h


def _is_local_host(host: str) -> bool:
    """Could this Host header have been typed at a browser pointed here?

    Loopback literals and `localhost` are the real UI. A single-label name
    (`testserver`, a container alias) is allowed because DNS rebinding needs a
    name the attacker can publish, and a publishable name is dotted; a dotted
    name or a non-loopback IP is exactly the rebinding case and is refused.
    """
    h = _split_host(host)
    if not h:
        return False                             # no Host: not a browser
    if h in ("localhost", "::1", "0:0:0:0:0:0:0:1") or h.endswith(".localhost"):
        return True
    if h.startswith("127."):
        # AUDIT F01-1: a loopback LITERAL, not merely a string that starts with
        # "127.". `Host: 127.0.0.1.evil.example` is a name the attacker can
        # publish and point at this server — the exact rebinding case this
        # guard exists for — and `startswith` waved it through.
        parts = h.split(".")
        return (len(parts) == 4 and all(
            p.isascii() and p.isdigit() and len(p) <= 3 and int(p) <= 255
            for p in parts))
    return "." not in h and ":" not in h


def _is_own_address(host: str, server: str) -> bool:
    """Is this Host the very address the connection was ACCEPTED on?

    A reverse proxy may rewrite Host to the container's own address, and
    Runpod's edge does exactly that: a pod reachable at
    `https://<pod-id>-11500.proxy.runpod.net` arrives as
    `Host: 100.65.29.116:11500`, its internal CGNAT address, which the guard
    refused — so `rigma up --host 0.0.0.0`, the documented deployment, was
    unreachable through the proxy.

    Admitting exactly that address costs the guard nothing: a rebinding page
    cannot forge Host (the browser sets it from the URL, and it is a forbidden
    header), and the address a socket was accepted on is not a name an attacker
    can publish. One property keeps it from becoming a hole: the Host must be an
    IP LITERAL. `scope["server"]` is the socket's own address under uvicorn, but
    an ASGI test client — and any server that derives it from the request —
    makes it echo the Host header, which would reduce this to "Host == Host" and
    switch the guard off (test_a_rebound_dns_name_is_refused_even_on_a_get
    caught exactly that).

    This comparison alone did NOT hold on a real pod, which is why
    `_is_private_literal` below exists.
    """
    h, s = _split_host(host), _split_host(server)
    if not h or not s or h != s:
        return False
    try:
        ipaddress.ip_address(h)
    except ValueError:
        return False
    return True


def _is_private_literal(host: str) -> bool:
    """An IP-literal Host in a range that is not globally routable.

    This is the rule that actually made `rigma up --host 0.0.0.0` reachable
    behind Runpod's edge. `_is_own_address` above compares Host against
    `scope["server"]`, and on a real pod that comparison did not match: the pod
    logged `Rigma version: 0.12.1`, so the code above was running, and it still
    answered 403 to `Host: 100.65.31.217` — its own CGNAT address, the address
    the edge had just dialled. Whatever that server reports in
    `scope["server"]`, the guard cannot depend on it, so the decision is made
    from the Host alone.

    What makes that safe is that the Host is not the attacker's to choose. A
    browser sets it from the URL and it is a forbidden header for fetch/XHR, so
    the only way to send `Host: 100.65.31.217` is to have the browser navigate
    to that address — which is not a rebinding attack. Rebinding needs a NAME
    the attacker can publish, and a name is not an IP literal: every dotted name
    still fails `_is_local_host` and lands here to be refused, including a name
    that exactly matches `scope["server"]`.

    The range test keeps the rest of the internet out. A public literal
    (`1.2.3.4`) is still refused unless it is also the address this connection
    arrived on. This admits loopback, RFC1918, CGNAT 100.64/10, link-local,
    unspecified, IPv6 ULA, and the IPv4-mapped forms of all of them — the
    addresses a container's own proxy can plausibly put in Host.
    """
    h = _split_host(host)
    if not h:
        return False
    try:
        addr = ipaddress.ip_address(h)
    except ValueError:
        return False
    # Decide a v4-mapped v6 literal by the v4 address inside it. `is_global` on
    # the v6 form only follows `ipv4_mapped` from 3.11.13 / 3.12.4 onward; on
    # the 3.11 the CI image ships, `::ffff:100.65.31.217` answers is_global=True,
    # so the CGNAT form this docstring promises to admit was refused there — the
    # one leg that failed the serve test was windows-latest / 3.11.
    mapped = getattr(addr, "ipv4_mapped", None)
    if mapped is not None:
        addr = mapped
    return not addr.is_global


def guard_request(host: str, origin: str, *, sec_fetch_site: str = "",
                  path: str = "", method: str = "GET",
                  server: str = "", off_loopback: bool = False) -> str:
    """Empty when the request may proceed; otherwise why it may not.

    `server` is `scope["server"][0]`: the address this connection arrived on.
    `off_loopback` is whether the UI is bound off loopback (`--host 0.0.0.0`).

    (REVIEW-2026-11 serve-security-3) `_is_private_literal` admits a Host only
    in that mode. It exists for a container behind a proxy that rewrites Host,
    and the argument that makes it safe - "Host is not the attacker's to
    choose" - stops holding exactly when such a proxy forwards a rebound name
    as its upstream address. A desktop bound to loopback has no such proxy, so
    there the rule only widened what the guard admits.
    """
    if (not _is_local_host(host) and not _is_own_address(host, server)
            and not (off_loopback and _is_private_literal(host))):
        # Name what it compared against. The first version of this message said
        # only what it refused, so a real pod's 403 could not be told apart from
        # "the fix is not deployed" without another deploy to find out.
        arrived = _split_host(server)
        return ("this server only answers to a loopback address; refusing a "
                "request addressed to " + (_split_host(host) or "no host")
                + (f" (the connection arrived on {arrived})" if arrived
                   else " (the connection's own address was not reported)"))
    o = (origin or "").strip()
    if o:
        if "://" not in o:
            return "refusing a request with an opaque Origin"
        netloc = o.split("://", 1)[1].split("/", 1)[0].lower()
        # (REVIEW-2026-11 serve-security-2) Behind a Host-rewriting proxy the
        # Origin is the public URL and never equals the rewritten Host, so
        # every POST from the page was refused. Accept it there when the
        # browser itself says same-origin (a page can neither forge nor
        # suppress Sec-Fetch-Site) over TLS: a rebinding page behind a LAN
        # proxy also says same-origin, but cannot get a TLS origin on its
        # own name through someone else's proxy.
        proxied_page = (off_loopback and not _is_local_host(host)
                        and o.lower().startswith("https://")
                        and (sec_fetch_site or "").strip().lower()
                        == "same-origin")
        if netloc != (host or "").strip().lower() and not proxied_page:
            return (f"refusing a cross-origin request from {o} — this server "
                    "answers only its own page")
    # AUDIT 13-1/13-5: a no-Origin GET is admitted by the Host/Origin rule, and
    # three GET routes do outbound or expensive work, so they need their own
    # proof that the caller is Rigma's page and not an attacker's <img>.
    if _work_route(path) and (method or "GET").upper() == "GET":
        why = _work_route_refusal(sec_fetch_site)
        if why:
            return why
    return ""


# AUDIT 13-1/13-5: routes that DO work on a GET — an outbound API call, a disk
# walk, or tens of MB of ranged reads and parsing. A page can drive these with
# <img>/<script>/<link>, which send no Origin, so the Host/Origin check alone
# does not cover them.
WORK_GET_ROUTES = ("/api/hf/repo", "/api/rag/discover", "/api/server/findings")


def _work_route(path: str) -> bool:
    p = (path or "").split("?", 1)[0].rstrip("/") or "/"
    return any(p == r for r in WORK_GET_ROUTES)


def _work_route_refusal(sec_fetch_site: str) -> str:
    """A browser sends `Sec-Fetch-Site` on EVERY request and a page can neither
    forge nor suppress it, so `same-origin` proves the request came from
    Rigma's own UI. An ABSENT header means a non-browser client (httpx, curl,
    the CLI), which a web page cannot impersonate — that is the fallback for
    them. Every other value (`cross-site`, `same-site`, `none`) is refused.
    """
    sfs = (sec_fetch_site or "").strip().lower()
    if not sfs or sfs == "same-origin":
        return ""
    return ("refusing a cross-site request to an API route that does work — "
            "only Rigma's own page (Sec-Fetch-Site: same-origin) may call it")


# AUDIT 13-1/13-5: a page that gets past the guard can still LOOP a work-doing
# GET. A per-route sliding window, in-process, is enough to stop the loop from
# pinning every worker thread and holding tens of MB each.
_RATE_WINDOW_S = 10.0
_RATE_MAX_PER_WINDOW = 6
_rate_hits: dict[str, list[float]] = {}
_rate_lock = threading.Lock()


def work_route_rate_limited(path: str, now: float | None = None) -> bool:
    """Record a hit on `path` and return whether it is now over its budget.

    `now` is injectable so a test can drive the window without sleeping.
    """
    key = (path or "").split("?", 1)[0]
    t = time.monotonic() if now is None else float(now)
    with _rate_lock:
        hits = [h for h in _rate_hits.get(key, []) if t - h < _RATE_WINDOW_S]
        hits.append(t)
        _rate_hits[key] = hits
        return len(hits) > _RATE_MAX_PER_WINDOW


class LocalOriginGuard:
    """Pure-ASGI so it cannot interfere with the SSE streams (AUDIT F39)."""

    def __init__(self, app, off_loopback: bool = False):
        self.app = app
        self.off_loopback = off_loopback

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)
        head = {k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in scope.get("headers") or []}
        path = scope.get("path", "")
        method = (scope.get("method") or "").upper()
        srv = scope.get("server") or ()
        why = guard_request(head.get("host", ""), head.get("origin", ""),
                            sec_fetch_site=head.get("sec-fetch-site", ""),
                            path=path, method=method,
                            server=(srv[0] if srv else ""),
                            off_loopback=self.off_loopback)
        status = 403
        if not why and _work_route(path) and method == "GET" \
                and work_route_rate_limited(path):
            why = "too many requests to a work-doing route — retry shortly"
            status = 429
        if why:
            _log.warning("refused %s %s: %s", scope.get("method"), path, why)
            return await JSONResponse({"error": why},
                                      status_code=status)(scope, receive, send)
        return await self.app(scope, receive, send)


# A drag-dropped model is streamed straight to disk, so the only thing that
# bounds it is what the sender declares. 512 GiB is far above any GGUF that
# ships today and far below "fill the volume by accident" (AUDIT F39).
UPLOAD_MAX_BYTES = 512 * 2**30
UPLOAD_FREE_MARGIN_BYTES = 2 * 2**30


def _sse(data: dict, event: str = "") -> bytes:
    head = f"event: {event}\n" if event else ""
    return (head + "data: " + json.dumps(data) + "\n\n").encode()


def _brief_args(args, limit: int = 3, width: int = 48) -> str:
    """A tool call's arguments on ONE console line (owner request 2026-10-23).

    The arguments are the most useful thing to see when a turn looks stuck: the
    difference between progress and a loop is usually `path=a` versus `path=b`,
    and a terminal that says only "tool: read_file" cannot show it. A full
    argument dump is a wall of JSON in a pane that has to stay scannable, so
    this keeps the first few pairs, clips each, and says how many were dropped
    instead of ending mid-word. ASCII only: a Windows console is not UTF-8.

    (REVIEW-2026-11 serve-security-1) Keys and value SIZES, never values. This
    line lands in the detached log and the container log, and a value is an
    Authorization header, a `--token` on a command line, or the owner's own
    prose handed to `remember` - printed before the call is even allowed. A
    size still tells a loop (`path:12` twice) from progress (`content:4012`).
    """
    if not isinstance(args, dict) or not args:
        return ""
    parts = []
    for key, val in list(args.items())[:limit]:
        text = val if isinstance(val, str) else json.dumps(
            val, ensure_ascii=True, default=str)
        name = str(key)[:width].encode("ascii", "replace").decode()
        parts.append(f"{name}:{len(text)}")
    more = len(args) - len(parts)
    if more > 0:
        parts.append(f"+{more} more")
    return "(" + ", ".join(parts) + ")"


def _with_prefill(prefill: str, text: str) -> str:
    """llama-server continues from a trailing assistant message AND echoes that
    prefix in its output, so `text` normally already begins with the prefill.
    Prepend it only for a (rare) engine that streams just the continuation —
    so the steered opening is never doubled (the echo case) nor lost."""
    if not prefill:
        return text
    if text.lstrip().startswith(prefill.strip()[:24]):
        return text
    return prefill + text


# How much room an EXTERNAL harness may take for one reply. The DSH SDK's own
# default is 256,000 tokens, which a 32K local server rejects outright, so the
# adapter always passes an explicit value and this is it.
EXTERNAL_MAX_TOKENS = 4096


def _public_port(upstream_port: int) -> int:
    """Rigma's OWN port — the one serving the UI and the /v1 passthrough.

    NOT `upstream_port`, which is llama-server. A backend pointed there talks to
    the engine directly and bypasses Rigma: the session, the weak-model repair
    layer and the idle-unload bookkeeping all go with it. That is the silent
    bypass the seam exists to prevent, and it is why this exists as one function
    instead of the same expression in two handlers.
    """
    return int((st.read_state() or {}).get("public_port") or 0) \
        or upstream_port + 1


def _turn_prompt(s: dict) -> str:
    """The text an external backend is asked to act on: the last user message.

    A content-parts message (vision) is reduced to its text parts. An external
    backend has its own image handling or none at all, and handing it a parts
    list it never asked for is how a turn dies on a schema error."""
    msgs = s.get("messages") or []
    last = msgs[-1] if msgs else None
    if not isinstance(last, dict) or last.get("role") != "user":
        return ""
    content = last.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text", "")) for p in content
                         if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _save_external_reply(sid: str, text: str, trace: list,
                         thinking: str = "", harness: str = "",
                         backend_session: str = "") -> None:
    """Persist what an external backend said into RIGMA's session.

    The backend owns its own transcript, so this is not the same record — this
    is the one the rail, the export and the context meter read. Loaded fresh and
    written under a revision guard, so a reply that took minutes cannot land on
    top of a rename or a second turn (the AUDIT F1/F4 shape).

    `harness` is recorded on the message so the badge survives a reload. It is
    only ever set for an EXTERNAL backend: a native reply needs no marker, and
    stamping every message with "native" would put a label on the ordinary case
    to explain the rare one.

    `backend_session` is the BACKEND's own handle on this conversation — MiniMax
    Code calls it a session id, and it is what lets the next turn continue
    instead of starting over. It is stored per backend under `harness_sessions`
    because it belongs to the chat, not to one reply, and because switching
    backends and back must not hand one backend's id to another.
    """
    fresh = sessions.load(sid)
    if fresh is None:
        return                      # deleted mid-turn: never resurrect it
    entry: dict = {"role": "assistant", "content": text}
    if thinking:
        entry["thinking"] = thinking
    if trace:
        entry["tool_trace"] = trace
    if harness and harness != _harness.NATIVE:
        entry["harness"] = harness
        # The LABEL too, not just the name. The transcript badge is rendered
        # from a persisted message, and making the UI join a name against
        # /api/harnesses to find its label would mean a badge that is blank
        # until a second request lands — or forever, in an exported transcript.
        _h = _harness.BACKENDS.get(harness)
        entry["harness_label"] = _h.label if _h else harness
        if backend_session:
            fresh["harness_sessions"] = {
                **(fresh.get("harness_sessions") or {}),
                harness: backend_session}
    fresh["messages"] = list(fresh.get("messages", [])) + [entry]
    try:
        sessions.save(fresh, base_rev=fresh[sessions.REV_KEY])
    except sessions.StaleWriteError:
        _log.warning("session %s moved under an external turn's write", sid)


_COMPACT_PROMPT = (
    "Summarize this conversation transcript into a dense digest for the model "
    "to continue from. Preserve: named characters/entities and their traits, "
    "established facts and decisions, tone/style commitments, and open threads. "
    "Write plain prose, no preamble, under 300 words.")

# auto-compact: when a turn leaves the window this full, summarize older messages
# so the NEXT turn starts small. Keep the most recent N verbatim.
AUTO_COMPACT_FRACTION = 0.92
# Sampler defaults for autonomous runs. A local model left to reason alone will
# repeat itself verbatim ("I will call view_images." x20) and never act; DRY
# penalises the repeated n-grams that make up such a loop, and the token cap
# guarantees a runaway turn ENDS so the loop can score it and nudge, instead of
# grinding for minutes. The user's own params always win.
# max_tokens must fit REAL work (25 detailed prompts + a thinking block), not
# just bound a loop — 8192 truncated legitimate output mid-sentence. DRY is what
# breaks repetition loops; this is only a runaway backstop.
RUN_PARAMS = {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2,
              # DRY scans RECENT output only. At the default (whole context)
              # it punished the model for faithfully re-emitting file content
              # it had legitimately read - chapters came back paraphrased and
              # compressed (live 2026-07-21). Loops live in the tail; distant
              # context is material, not repetition.
              "dry_penalty_last_n": 4096,
              "repeat_penalty": 1.05, "max_tokens": 20000,
              # low temperature in agent mode: at the default ~0.8 an IQ-quant
              # model's tool-call SYNTAX drifts nondeterministically and the
              # engine's strict parser misses it (live 2026-07-20 — the same
              # request parsed clean on replay). Creativity lives in the
              # mission content; the call syntax must be boring.
              "temperature": 0.3}
DRAFT_MIN_CHARS = 400   # prose this long in a run is WORK — never discard it
MAX_COMPLETION_CHALLENGES = 2   # refuse a premature task_complete at most
                                # twice, so a bad plan can't trap the run
SPILL_CHARS = 12000     # above this a tool result goes to DISK, not context
SPILL_PREVIEW = 1500    # how much of it the model sees inline
# R3-RUN-3: the spill directory was never pruned, so a long run that polled
# `job_output` every turn left thousands of full-size files behind. Bounded by
# BOTH count and total bytes, because either alone can be defeated (a few huge
# pages, or very many small ones).
SPILL_KEEP = 200        # newest N spill files kept
SPILL_MAX_BYTES = 256 << 20     # …and never more than this in total
_SPILL_EXEMPT = {"read_file"}   # the recovery tool must never spill itself
RESULT_MAX = 8000       # persisted tool-result cap. In one-action mode this
                        # is the ONLY copy the model sees, so a tight cap
                        # silently turns read_file into 'read the first N bytes'
# How often a turn in flight writes what it has generated so far into the
# session as a `partial` message. 20s is a compromise measured against the
# cost: one save re-serialises the row (~1ms after the F16 digest guard), and
# a refresh at the worst possible moment costs at most 20s of prose instead of
# the whole eight-minute reply.
# AUDIT F7: docs/audit-2026-09-04-full.md
CHECKPOINT_SECS = 20.0

# SSE events that mean "the engine is about to do a long silent piece of work"
# — the headless watchdog grants the generous PREFILL budget after one of
# these instead of the tight inter-token budget.
# AUDIT F12: docs/audit-2026-09-04-full.md
PREFILL_EVENTS = (b"event: tool", b"event: housekeeping")

# SSE events that are NOT engine output. They say something about the turn
# rather than about the model, so they are no evidence that the prefill
# finished — the watchdog must leave its expectation alone when one arrives.
#
# This is not hypothetical: `harness` is emitted before the first token, and
# treating it as a token dropped the very next wait to the tight inter-token
# budget, freezing exactly the slow-prefill runs PREFILL_SECS exists to protect
# (caught by tests/test_autonomous_run.py, 2026-09-21).
CONTROL_EVENTS = (b"event: harness",)

ARCHIVE_MAX = 400       # keep the archive tail bounded; the digest
                        # carries meaning, the archive is convenience
RUN_CTX_BUDGET = 32768   # autonomous runs keep durable state on DISK, so they
                         # don't need the engine's full window; dragging ~120k
                         # tokens through every action is the dominant per-action
                         # cost and dilutes attention badly on a 3B-active model.
                         # Clamped to the engine's real ctx, so lowering the
                         # engine to -c 16384 automatically wins.
# chars per token — FALLBACK only, used when the engine has not yet reported
# prompt_tokens for the session. The live path measures the real ratio
# (session chars ÷ engine ptoks) per turn, because the mix of prose and
# Windows paths swings the true value between ~1 and ~4 and a wrong guess in
# the high direction lets masking "succeed" in chars while still over budget
# in tokens. No tokeniser on purpose: this only thresholds, and loading one
# costs RAM on a box whose VRAM is fully committed to the model.
CHARS_PER_TOKEN = 3
AUTO_COMPACT_KEEP = 16  # one action = TWO messages now (assistant + TOOL
                        # RESULT), so 8 kept only ~4 actions of history

# --- slot pinning (llama-server runs --parallel 2 --kv-unified) --------------
# The user's conversation owns slot 0; every aux request (auto-title,
# compaction, delegate helper, mission compile, memory judge) is pinned to
# slot 1. With one slot, each aux call evicted the conversation's prompt
# cache and the next real turn re-prefilled the whole history — 30-90s dead
# time per action on long runs. Similarity routing would usually get this
# right; explicit pinning is deterministic.
MAIN_SLOT = 0
AUX_SLOT = 1

# What the main slot is currently warm for, and where each conversation's last
# prefix snapshot was taken. Deliberately in-process: losing it on restart costs
# one extra restore, and persisting it would be another thing that could
# disagree with what the engine actually holds.
#
# `warm_key` is "<engine generation>:<prefix key>", not the bare prefix key.
# It asserts what the LIVE engine's slot 0 holds, and that is only true while
# that engine process is the one running: a switch away and back, a crash plus
# a manual Load, or `rigma up` under a UI that stayed alive all leave the same
# snapshot keyed identically but slot 0 empty. A bare key then skipped the
# restore and re-prefilled the whole history from a snapshot sitting on disk
# (AUDIT 02-2). The generation changes on every launch, so the assertion cannot
# outlive the process it describes.
#
# `last_points` is keyed by (config fingerprint, session), NOT one value for the
# whole process. The growth heuristic is per-prefix-chain: with one global
# `last_point`, a long chat A made a new short chat B look like it had not grown
# ("behind" A by token count and message count), so B was never snapshotted and
# re-prefilled from zero after a restart (AUDIT 02-5). Keying by fingerprint as
# well means a config change starts a fresh growth measurement instead of
# comparing against a chain whose snapshots no longer apply.
_PREFIX_STATE: dict = {"warm_key": "", "last_points": {}}


def _prefix_ctx():
    """(port, snapshot dir, config fingerprint, engine generation) or None.

    The fingerprint is the one recorded at launch — the same value the whole-
    slot cache uses — so a snapshot can never be selected for an engine running
    a different quant, context or layer split. The generation names the engine
    PROCESS (pid plus its create time), which is what `warm_key` is really an
    assertion about: a fresh process starts with an empty slot 0.
    """
    from . import state as _st
    from .runtime import rigma_home
    s = _st.read_state() or {}
    fp = s.get("kv_fp") or ""
    if not fp or s.get("unloaded") or not s.get("public_port"):
        return None
    from .kvcache import generation
    return (int(s["public_port"]) - 1, rigma_home() / "sessions", fp,
            generation(s))


def _note_slot0(chat: str | None) -> None:
    """Record what the running engine's slot 0 is about to hold: `chat`, or
    None when llama-server picks the slot and so nobody knows.

    A permanent delete (owner request 2026-11-02) erases the deleted chat from
    the live engine, and reads this to avoid erasing a DIFFERENT chat's
    multi-minute prefill for nothing. Never raises."""
    try:
        from . import kvcache
        from . import state as _st
        from .runtime import rigma_home
        s = _st.read_state() or {}
        if s.get("unloaded") or not s.get("public_port"):
            return
        kvcache.note_resident(rigma_home() / "sessions",
                              kvcache.generation(s), chat)
    except Exception:
        pass


def _prefix_warm(msgs: list[dict], chain: str = "") -> None:
    """Restore the deepest snapshot that this conversation starts with.

    Skipped when the slot is already warm for that exact prefix: the live slot
    holds at least as much as the snapshot and restoring would be a slower way
    to arrive at the same place. `chain` names the conversation, so the growth
    bookkeeping below is per-chain rather than process-wide (AUDIT 02-5).
    """
    # every turn that reaches here is about to put `chain` in slot 0, warm or
    # not — "" (no id) is the one case that cannot say whose it is
    _note_slot0(chain or None)
    try:
        ctx = _prefix_ctx()
        if ctx is None:
            return
        port, save_dir, fp, gen = ctx
        from . import prefixcache
        points = prefixcache.prefix_keys(msgs, fp)
        hit = prefixcache.best_match(points, prefixcache.available(save_dir))
        warm_key = f"{gen}:{hit.key}" if hit is not None else ""
        if hit is None or warm_key == _PREFIX_STATE["warm_key"]:
            return
        if prefixcache.warm(port, save_dir, hit.key, slot=MAIN_SLOT,
                            chat=chain) is None:
            _PREFIX_STATE["warm_key"] = warm_key
            _PREFIX_STATE["last_points"][(fp, chain)] = hit
    except Exception:
        pass          # a cold start is slow, never wrong


def _prefix_snapshot(msgs: list[dict], chain: str = "") -> None:
    """Snapshot the finished turn, if this conversation's prefix has grown
    enough to be worth the gigabytes and the seconds."""
    try:
        ctx = _prefix_ctx()
        if ctx is None:
            return
        port, save_dir, fp, gen = ctx
        from . import prefixcache
        points = prefixcache.prefix_keys(msgs, fp)
        if not points:
            return
        tip = points[-1]
        last = _PREFIX_STATE["last_points"].get((fp, chain))
        if not prefixcache.should_snapshot(tip, last):
            return
        # `chat` and `fp` are what a permanent delete (owner request
        # 2026-11-02) needs to find this dump again: the key alone says
        # neither whose conversation it is nor which config it was keyed under
        if prefixcache.snapshot(port, save_dir, tip.key, slot=MAIN_SLOT,
                                meta={"n_messages": tip.n_messages,
                                      "approx_tokens": tip.approx_tokens,
                                      "fp": fp},
                                chat=chain) is None:
            from . import db
            if chain and not db.is_live(chain):
                # the chat was deleted while this turn ran: gigabytes of its
                # engine state must not be the one thing that survives the
                # delete (review 2026-11)
                prefixcache.purge(save_dir, chain, {tip.key})
                return
            _PREFIX_STATE["warm_key"] = f"{gen}:{tip.key}"
            _PREFIX_STATE["last_points"][(fp, chain)] = tip
            prefixcache.evict(save_dir)
    except Exception:
        pass          # never cost the user a turn to save one
# models whose template/engine rejected tool_choice:"required" (HTTP 400) —
# forcing is skipped for them from then on and the rescue parser carries
# the load, exactly as before
_TOOL_CHOICE_UNSUPPORTED: set = set()

# The reasoning-effort levels the LOADED chat template accepts. Templates raise
# on a level they do not know and the engine answers the turn with a 500, so
# the level sent is chosen from this set. b13037 publishes it in `/props`
# `chat_template_caps` (Qwen4: low/high/xhigh; Qwen3.8: low/medium/xhigh;
# a template without the kwarg: supports_reasoning_effort false). A build that
# does not publish it gets the Qwen3.8 set, the one every earlier template
# Rigma met accepted. Keyed by engine process, so a relaunch is asked again;
# a failed ask is not remembered.
_TEMPLATE_EFFORTS: dict[tuple, tuple[str, ...]] = {}
_UNPUBLISHED_EFFORTS = ("low", "medium", "xhigh")
_EFFORT_ORDER = ("minimal", "low", "medium", "high", "xhigh", "max")


async def _template_efforts(client, state: dict) -> tuple[str, ...]:
    key = (state.get("model", ""), state.get("engine_pid"),
           state.get("engine_started_at"))
    if key in _TEMPLATE_EFFORTS:
        return _TEMPLATE_EFFORTS[key]
    try:
        r = await client.get("/props", timeout=5.0)
        props = r.json() if r.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        props = None
    if not isinstance(props, dict):
        return _UNPUBLISHED_EFFORTS
    caps = props.get("chat_template_caps")
    if not isinstance(caps, dict) or "supports_reasoning_effort" not in caps:
        levels = _UNPUBLISHED_EFFORTS
    elif not caps["supports_reasoning_effort"]:
        levels = ()
    else:
        published = caps.get("reasoning_effort_levels")
        levels = (tuple(lv for lv in published if isinstance(lv, str))
                  if isinstance(published, list) else ()) or _UNPUBLISHED_EFFORTS
    _TEMPLATE_EFFORTS[key] = levels
    return levels


def _effort_for_template(effort: str, levels: tuple[str, ...]) -> str:
    """The level to send for a session's named effort: itself when the template
    takes it, else the nearest level it does take (a tie goes to the higher),
    "" when it takes none."""
    if effort in levels:
        return effort
    known = [lv for lv in levels if lv in _EFFORT_ORDER]
    if not known:
        return ""
    at = _EFFORT_ORDER.index(effort)
    return min(known, key=lambda lv: (abs(_EFFORT_ORDER.index(lv) - at),
                                      -_EFFORT_ORDER.index(lv)))

# --- Autonomous Mode tunables (see docs/.../autonomous-mode-design.md) ---
IDLE_SECS = 90.0        # inter-token idle: frozen only if the stream STALLS this long
PREFILL_SECS = 420.0    # first-token CEILING (not a delay): prefill on a big context
                        # / slow GPU can take minutes. Nothing waits this long unless
                        # the engine is genuinely dead; a normal turn starts instantly
TICK_SECS = 5.0         # how often a waiting turn reports "still working" to the UI
KEEPALIVE_POLL_SECS = 30.0   # how often idle auto-unload looks at the clock
# B4: how long the ACP reader thread waits for the user to answer an elicitation
# (`ask_user`) before declining. SHORTER than the permission wait on purpose —
# NO CLIENT RENDERS ELICITATION YET, so a long wait would hang the turn for the
# full permission timeout before the same decline. Raise this toward
# `_APPROVAL_WAIT_SECS` when the UI ships the question card. See OD-8.
QUESTION_WAIT_SECS = 5.0
LIVE_MAX = 80           # rolling live-activity entries kept on a run for the UI
DELETE_WAIT_SECS = 15.0  # how long a delete waits for the chat's turn to stop
LIVE_TEXT_MAX = 1200    # per streamed-text entry; the tail is kept and marked
LIVE_RESULT_MAX = 900   # per tool-result entry in the feed (display only)
# bookkeeping ≠ work: these move no real work forward on their own
_BOOKKEEPING_TOOLS = {"manage_plan", "task_complete"}
K_ERROR = 8             # consecutive all-error turns before "stalled"
K_LAZY = 3              # consecutive no-tool / repeat turns before "stalled"
# How long a run may sit paused waiting for an ANSWER (the model paused itself
# with `ask_user`) before the slot is released. An owner-initiated pause — the
# pause button, with no pending question — is a deliberate choice and is never
# expired; this bound is for the run asking a question and then holding the one
# run slot indefinitely (AUDIT F44).
PAUSE_MAX_SECS = 3600
K_STEP_ATTEMPTS = 6     # turns spent on ONE plan step before it's marked
                        # blocked and the run routes around it — the graded
                        # response between "keep hammering" and "give up"
M_FROZEN = 2            # consecutive frozen turns before "frozen"
T_REMIND_SECS = 600     # (unused directly; cadence is turn-based below)
K_REMIND = 8            # anti-restart checkpoint every N turns. The mission is
                        # pinned in the system prompt every turn, so this exists
                        # only to say "keep going, here's what's done" — every
                        # injected token is prefill cost on a slow local model
MAX_EXTERNAL = 50       # paid/external tool-call cap per run (ask_gemini/http)
_EXTERNAL_TOOLS = {"ask_gemini", "http_request"}


class FrozenTurnError(Exception):
    """A turn produced no output for IDLE_SECS — the engine is hung."""


# The run's session runs under THIS system prompt (not the generic chat default)
# — a weak local model will not start calling tools on its own without being
# told, plainly and firmly, that it is a tool-using agent.
#
# The text now lives in `prompt.py` as named, ordered sections (agent.identity,
# agent.loop, agent.no_fabrication, …), so each rule is individually testable
# and a model that cannot use a tool is not told to call it. This name is kept
# because the value and the call sites are otherwise unchanged, and
# tests/test_prompt_sections.py asserts the assembled text is byte-for-byte what
# the old inline literal produced.
AGENT_SYSTEM_PROMPT = _prompt.agent_prompt()


def _tool_surface(run_id: str) -> str:
    """Which tool surface a session is advertised, for a run or a plain chat.

    One decision with two readers: the round loop, which builds the specs, and
    the Run's system prompt, which may only name tools those specs advertise.
    They are assembled in different handlers, so computing the rule twice is how
    the prompt ends up describing `web_search` to a focused Run that was never
    offered it — the same disagreement `_engine_has_vision` exists to prevent
    for vision. RIGMA_TOOL_SURFACE=all reverts a focused Run without a code
    edit, for an A/B on real hardware."""
    want = (os.environ.get("RIGMA_TOOL_SURFACE")
            or ("focused" if run_id else "all")).strip().lower()
    return want if want in ("all", "focused") else "all"


def _prompt_caps(registry=None, *, run_id: str = "run",
                 profile: str = "all") -> set[str]:
    """The capabilities the agent prompt may describe: what the model can do,
    and what its surface actually carries.

    `profile` is the run profile, and it is load-bearing (AUDIT 05-1):
    `tools.tool_specs` withholds `kind == "exec"` under `confined` and the
    network tools under `no-network`, so a prompt built without the profile told
    a confined run to call `run_shell`/`run_python` — tools its own surface had
    already dropped and `use_tools` cannot unlock."""
    caps = {"vision"} if _engine_has_vision(registry) else set()
    if _tool_surface(run_id) == "all":
        caps.add("extended")
    if profile != "confined":
        caps.add("exec")
    if profile != "no-network":
        caps.add("network")
    return caps


def _engine_has_vision(registry=None) -> bool:
    """Whether the model that is loaded can see images.

    One reader for one fact. The chat handler gates the vision TOOLS on it
    (`tools.tool_specs`, needs="vision") and the Run's system prompt gates the
    vision ADVICE on it; naming `view_images` in a prompt for a model the tool
    surface withheld it from is two copies of one question disagreeing, which is
    exactly the failure `prompt.py` was introduced to stop."""
    try:
        from .registry import Registry
        reg = registry if registry is not None else Registry.load()
        mdl = (st.read_state() or {}).get("model", "")
        return "vision" in reg.models[mdl].capabilities
    except Exception:
        return False


# Sessions with a turn streaming in them right now. MODULE scope, not a
# `build_app` local: D3a — a reloaded chat has to be able to ask whether a turn
# is still running, and a test has to be able to say so without an engine.
# `build_app` keeps a local alias (`_streaming = STREAMING`) so the routes'
# closure cells are unchanged for the tests that read them. In-memory on
# purpose: a server restart ends every turn.
STREAMING: set[str] = set()


def _model_last_used() -> dict:
    """The `last_used` map from stats.json — {model slug: epoch seconds}.

    D2: the nearest honest first-load signal. Usage stats are best-effort (the
    turn loop swallows their write failures), so a missing or unreadable file
    means "no evidence", never an error on a read-only route.
    """
    try:
        f = st.rigma_home() / "stats.json"
        data = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        last = data.get("last_used") if isinstance(data, dict) else None
        return last if isinstance(last, dict) else {}
    except Exception:
        return {}


def _run_is_drivable(run) -> bool:
    """Can the run loop actually drive this loaded record?

    A18c. `runs.load` is a bare `json.loads`, so a VALID-JSON file that is not
    the record the loop needs parses fine and is still unusable: `{}` (no
    `session_id` at all), `[]` (not even a dict), or `{"session_id": null}` /
    `{"session_id": ""}`. A18 only guarded `load` returning None, so these died
    at `run["session_id"]` exactly as the unreadable case did — same wedge, same
    claimed slot, same "run has no driver" 409s.

    "Drivable" is the minimum the loop dereferences before it can do anything: a
    dict with a non-empty `id` and a non-empty string `session_id`. `id` is
    required too because every write path (`runs.save`, `set_status`) needs it,
    and a record without one would only move the wedge to the first save.
    """
    if not isinstance(run, dict):
        return False
    rid = run.get("id")
    sid = run.get("session_id")
    return (isinstance(rid, str) and bool(rid.strip())
            and isinstance(sid, str) and bool(sid.strip()))


def _load_run_for_loop(runs_mod, run_id: str):
    """`(run, readable)` for the run loop.

    R3-RUN-5. `runs.load` returns None for BOTH "the file is gone" and "I could
    not parse/read it", and the loop treated both as "stop, quietly". A transient
    read failure therefore left the run claiming to be running with nothing
    driving it. Retried briefly here — the realistic cause is a Windows sharing
    violation against the `_atomic_write` replace, which is gone in milliseconds —
    and the caller turns a still-unreadable state into a terminal status.

    A18c: a readable-but-UNUSABLE record (`{}`, `[]`, a null session_id) is
    "unreadable" for the loop's purposes — it is retried like a failed read and,
    if it persists, the caller releases the slot instead of the loop dying on the
    next subscript. `_run_is_drivable` is the test.

    `readable` is False only when the run directory exists but its state could not
    be read (or is not drivable). A genuinely deleted run reports (None, True) so
    the loop stops without inventing a status for a run nobody can see any more.
    """
    for attempt in range(3):
        try:
            run = runs_mod.load(run_id)
        except Exception:
            run = None
        if run is not None and _run_is_drivable(run):
            return run, True
        try:
            if not runs_mod.run_dir(run_id).exists():
                return None, True          # deleted: not our state to write
        except Exception:
            return None, True
        if attempt < 2:
            time.sleep(0.05 * (attempt + 1))
    return None, False


# A18d(2): the counter that makes two backups in the same second impossible to
# collide. Process-wide and monotonic; the pid is in the name too, so two
# processes releasing at the same instant cannot collide either.
_UNREADABLE_SEQ = itertools.count(1)


def _preserve_unreadable_run(src: Path) -> Path | None:
    """Copy an unreadable `run.json` aside, returning where, or None.

    A18d(2). The old name was `<ts>` second-granular and guarded by
    `not dst.exists()`, so two releases inside one second kept only the FIRST
    backup and silently dropped the second run's bytes. The name now carries the
    pid and a process-wide counter, so two releases can never name the same file
    and the guard is gone. It is not "overwrite deliberately": each release gets
    its own name, so there is nothing to overwrite.

    A18d(1). The copy used to be a bare `except Exception: pass`. `shutil.copy2`
    can fail on the same transient Windows sharing violation that `_atomic_write`'s
    `_replace_retrying` survives — so the terminal write would succeed and
    overwrite the original with NO backup and no trace. A failed copy is now
    retried briefly (the cause is transient) and then logged at WARNING with the
    exception. The caller still writes the terminal status: releasing the slot
    with an honest terminal record matters more than preserving bytes
    `runs.load` could not parse, and leaving `run.json` saying `running` is the
    exact failure this path exists to close.
    """
    dst = src.with_name(
        f"run.json.unreadable-{int(time.time())}-{os.getpid()}"
        f"-{next(_UNREADABLE_SEQ)}")
    last: Exception | None = None
    for attempt in range(3):
        try:
            shutil.copy2(src, dst)
            return dst
        except FileNotFoundError:
            return None                     # nothing to preserve
        except Exception as e:              # noqa: PERF203 — bounded retry
            last = e
            time.sleep(0.05 * (attempt + 1))
    _log.warning(
        "run: could not copy an unreadable run.json aside after retries (%s) — "
        "the terminal release will overwrite it with no backup", last)
    return None


def _read_run_bytes(runs_mod, run_id: str):
    """`(parsed, may_replace)` from a DIRECT read of this run's `run.json`.

    DR1. `runs.load` collapses two different failures into `None`: the bytes
    could not be READ (a transient sharing violation against `_atomic_write`'s
    replace, gone in milliseconds) and the bytes were read but do not PARSE.
    Only the second is evidence that the file on disk is bad. The release path
    treated both as "unusable" and replaced whatever was there with a 4-field
    stub, so a lock that cleared a moment later left a GOOD record overwritten:
    `session_id`, `mission`, `spec`, `deadline` and every counter gone, and
    `restart_run` answering 409 "the run's chat session was deleted" for good.

    `may_replace` is False ONLY when the read itself raised — the bytes may be a
    perfectly good record and must be left alone. A missing file is True: there
    is nothing to lose and a terminal record is an improvement. Bytes that were
    read and do not parse are True too: the file is genuinely unusable, so a
    minimal terminal record plus a copy-aside is the best available answer.
    """
    try:
        path = runs_mod.run_dir(run_id) / "run.json"
    except Exception:
        return None, False
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, True
    except Exception:
        return None, False
    try:
        return json.loads(text), True
    except Exception:
        return None, True


def _release_unreadable_run(runs_mod, run_id: str,
                            reason: str) -> dict | None:
    """Release the one-run slot for a run whose state cannot be read.

    A18 / R3-RUN-5. `runs.load` returns None for BOTH "the file is gone" and "I
    could not read it"; `_load_run_for_loop` retries and tells the two apart.
    When the state is STILL unreadable there is no run dict to hand `set_status`
    — and `runs.active()` cannot see the run either, because it loads the same
    file, so `set_status`'s own slot release never fires. Left alone, the loop
    died there and run.json stayed `running` with active.json still pointing at
    it: pause and inject answered 409 "run has no driver", restart 409 "run is
    running", a new run 409 "a run is already active". Only Stop cleared it.

    A18c: "unreadable" includes a VALID-JSON record that is not drivable — `{}`,
    `[]`, `{"session_id": null}`. `runs.load` parses those happily, so they
    reached `run["session_id"]` and wedged identically; `_run_is_drivable` is the
    single test both this and `_load_run_for_loop` use.

    So the slot is released explicitly: a terminal status for the id we were
    asked to drive, then the active pointer dropped when it points here. A
    minimal record is written only when the bytes on disk were READ and cannot
    be used, and whatever was there is copied aside first (see
    `_preserve_unreadable_run`) — a release must be recoverable, not
    destructive. When the READ itself fails the file is left exactly as it is:
    it may be a good record a transient lock hid from us, and a backup nobody
    reads back is not recovery. `restart` then reattaches from the real record.

    Returns the record it released, when it could recover one, so the caller can
    still run the end-of-run cleanup for that run's session (DR8).

    A18d(3): when `run.json` is unreadable AND unwritable the terminal status
    cannot land, so it keeps saying `running` on disk even though the slot IS
    released. There is no way to fix that from here — the lock that fails the
    `os.replace` fails any rename we could try instead — so the failure is logged
    at ERROR naming that residual rather than a bare "could not write".
    """
    run = None
    try:
        run = runs_mod.load(run_id)      # the lock may have cleared by now
    except Exception:
        run = None
    if not _run_is_drivable(run) or run.get("id") != run_id:
        # A18c: a readable-but-unusable record (`{}`, `[]`, a null/empty
        # session_id) cannot be handed to `set_status` — it has no id to write
        # to — so it takes the same minimal-record path as an unreadable file.
        # DR1: a record whose `id` is NOT ours is discarded for the same reason
        # `set_status` writes through `run["id"]` — releasing A must never write
        # into B's run directory.
        run = None
    if run is None:
        parsed, may_replace = _read_run_bytes(runs_mod, run_id)
        if _run_is_drivable(parsed) and parsed.get("id") == run_id:
            # DR1: the load failed but the file reads fine now — the lock has
            # cleared. Use the REAL record, so the terminal status keeps
            # session_id, mission, spec and the counters and `restart_run` still
            # reattaches instead of 409-ing on a missing session.
            run = parsed
        elif may_replace:
            # The bytes were READ and do not parse (or there are none): the file
            # is genuinely unusable, so a minimal terminal record is an
            # improvement — but keep a copy of whatever was there first.
            try:
                src = runs_mod.run_dir(run_id) / "run.json"
                if src.exists():
                    _preserve_unreadable_run(src)
            except Exception:
                _log.warning("run %s: could not inspect run.json to back it up",
                             run_id, exc_info=True)
            run = {"id": run_id}
        # else: the READ itself failed. `run.json` is left alone — overwriting
        # it is the data loss DR1 is about, and only the slot is released below.
    if run is not None and run.get("status") not in runs_mod.TERMINAL:
        try:
            runs_mod.set_status(run, "interrupted", reason)
        except Exception:
            _log.exception(
                "run %s: could not write a terminal status — the slot is "
                "released, but run.json still says 'running' because the file "
                "is unreadable AND unwritable", run_id)
    # The pointer is read directly, by id: `runs.active()` returns None for an
    # unreadable run, and clearing unconditionally could free a DIFFERENT run's
    # slot — a new run may have started since this one wedged.
    raw = None
    try:
        raw = json.loads(runs_mod._active_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        raw = None
    except Exception:
        # DR8: an unreadable pointer is NOT this run's claim. `runs.active()`
        # returns None for it, so a new run may already have started and own the
        # slot; clearing here would drop THAT run's claim.
        raw = None
    if isinstance(raw, dict) and raw.get("id") == run_id:
        try:
            runs_mod.clear_active()
        except Exception:
            _log.exception("run %s: could not release the active slot", run_id)
    return run


def _reconcile_orphaned_runs(runs_mod=None, *, driven_ids=()) -> None:
    """A run that says "running" at boot is lying: no task is driving it.

    Before this hook existed, any restart mid-run (crash, Windows update reboot,
    manual restart) left active.json wedged at status=running — and start_run
    409s while a run is active, so EVERY future run was blocked until someone
    hand-cleared the file. On a machine doing 20-hour unattended jobs, a reboot
    permanently disabled the feature.

    DR1-residual: the pointer alone is not enough. When a run's `run.json` could
    not be READ at release time, `_release_unreadable_run` leaves the file
    untouched (DR1: it may be a good record a transient lock hid) and clears
    active.json — so `runs.active()` returns None and this hook was blind to it.
    `restart_run` then answered 409 "run is running" ACROSS REBOOTS, and
    pause/resume/inject 409 "run has no driver": a dead end only Stop cleared.

    So the sweep below reads every run DIRECTORY, not just the pointer. At boot
    the lock that failed the read is gone, so a `run.json` that still says
    `running`/`paused` is read again and given the same honest terminal status.
    `runs.load` is used deliberately, never a direct overwrite: a file that still
    cannot be READ is left exactly as it is (DR1's guarantee), and a record whose
    `id` is not its directory name is skipped, so releasing A never writes into
    B's directory. `driven_ids` names the runs a live task is driving — empty at
    boot — so a caller can never reconcile a run that is actually being driven.

    DR3-4: `driven_ids` only knows THIS process's tasks, and two Rigma processes
    can share one RIGMA_HOME (the CLI's own "pass a different --port" invites a
    second instance). A run being driven by another LIVE process is not an
    orphan, so `runs.driver_is_live_elsewhere` is asked before either branch
    writes — otherwise this sweep would force a live run terminal, and `save`'s
    sticky-terminal rule would propagate that to its real driver. A record with
    no stamp, or whose stamp is our own process or a dead/reused pid, is still
    reconciled, so DR1-residual stays closed.
    """
    if runs_mod is None:
        from . import runs as runs_mod
    try:
        a = runs_mod.active()
        if (a and a.get("status") in ("running", "paused")
                and not runs_mod.driver_is_live_elsewhere(a)):
            # 'interrupted', NOT 'stopped': the user never asked for this,
            # and everything needed to continue is still on disk — the UI
            # offers Resume for exactly this state
            runs_mod.set_status(a, "interrupted", "server restarted mid-run")
    except Exception:
        _log.exception("startup: run reconciliation failed")
    try:
        for d in sorted(runs_mod._runs_dir().iterdir()):
            if not d.is_dir() or d.name in driven_ids:
                continue
            run = runs_mod.load(d.name)
            if (not isinstance(run, dict) or run.get("id") != d.name
                    or run.get("status") not in ("running", "paused")
                    or runs_mod.driver_is_live_elsewhere(run)):
                continue
            try:
                runs_mod.set_status(run, "interrupted",
                                    "server restarted mid-run")
            except Exception:
                _log.exception("startup: could not reconcile run %s", d.name)
    except Exception:
        _log.exception("startup: orphaned-run sweep failed")


def _patch_session(sid: str, body: dict) -> dict | None:
    """Apply only the fields in `body` to a session, without clobbering a turn.

    R3-STORE-3. The grants endpoint is used WHILE a turn is running — that is
    what it is for: the model asks to run a command, the user arms `allow_code`,
    the turn continues. The old code did `s = sessions.load(sid)`, mutated it and
    `sessions.save(s)`, and `save` writes the WHOLE row. The turn loop appends
    assistant and tool messages to its own copy and saves that copy, so whichever
    wrote last won outright: arming a grant mid-turn could silently discard the
    messages the turn had just produced, and the next turn started from a
    transcript missing its own last exchange.

    The mechanism to prevent exactly this already existed and was simply not
    used here: `sessions.save(s, base_rev=...)` writes only while the stored row
    is still at that revision and raises `StaleWriteError` otherwise. So the fix
    is to pass the revision we read and, when it has moved, re-read and re-apply
    — the concurrent writer's messages are then preserved and only the named
    fields are ours.
    """
    from . import sessions as _sess
    for _ in range(5):
        s = _sess.load(sid)
        if s is None:
            return None
        rev = s.get(_sess.REV_KEY)
        for k in _sess.MUTABLE_FIELDS:
            if k in body:
                s[k] = body[k]
        if "title" in body:
            # an explicit rename is the user's word — auto-titling never
            # overwrites it afterwards
            s["title_source"] = "user"
        try:
            _sess.save(s, base_rev=rev)
            return s
        except _sess.StaleWriteError:
            continue        # a turn wrote first: re-read and re-apply
    # Five collisions in a row means a turn is saving continuously; the grants
    # still have to land, so take the unconditional write rather than fail.
    # A chat deleted meanwhile refuses even that (review 2026-11: a save may
    # never bring a purged id back), which is "no such session" to the caller.
    try:
        _sess.save(s)
    except _sess.StaleWriteError:
        return None
    return s


def _prune_spills(out) -> None:
    """Bound the spill directory: newest `SPILL_KEEP` files, or 256 MB.

    R3-RUN-3. Nothing ever removed these, and one is written per oversized tool
    result — `job_output` (a 64 KB ring), a `fetch_url` page, a grep listing. A
    long unattended run that polls `job_output` every turn left thousands of
    files holding the full text of each, with no total bound anywhere. That is
    the run filling the disk the fit math and the pull precheck both assume is
    free.

    Best-effort and never fatal: a spill that cannot be pruned is still a spill
    the model can read, which is the point of writing it. Newest-first by mtime,
    because the model is far more likely to go back for what it just produced.
    """
    try:
        files = [f for f in out.iterdir() if f.is_file()]
    except OSError:
        return
    if len(files) <= SPILL_KEEP:
        try:
            total = sum(f.stat().st_size for f in files)
        except OSError:
            return
        if total <= SPILL_MAX_BYTES:
            return
    try:
        files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
    except OSError:
        return
    total = 0
    for i, f in enumerate(files):
        try:
            total += f.stat().st_size
        except OSError:
            continue
        if i < SPILL_KEEP and total <= SPILL_MAX_BYTES:
            continue
        try:
            f.unlink()
        except OSError:
            pass


def _spill_big_result(name: str, result: str, tctx: dict) -> str:
    """A huge tool result is written to DISK and replaced with a preview plus the
    exact call to read the rest. Truncating throws the data away; spilling keeps
    it and hands the model a way back to it.

    read_file is exempt on purpose: it is the recovery tool, so spilling it would
    make paging trigger the very mechanism it exists to escape.

    R3-TOOL-7: the file goes INSIDE THE WORKSPACE, not under `rigma_home()`.
    The instruction below tells the model to read the spill back with
    `read_file`, but the read gate refuses any absolute path outside the
    workspace without `allow_absolute_reads` — and the default workspace is the
    home directory only by coincidence. So in every project workspace, and in
    every autonomous run (which sets its own), a large result was replaced by an
    instruction that could not succeed: the data was on disk and unreachable,
    with nothing saying the missing piece was a grant. Writing into the
    workspace makes the recovery path work wherever the chat is pointed, and
    `.rigma-results` is in `IGNORE_DIRS` so Rigma's own scratch output does not
    show up in the model's own searches."""
    from pathlib import Path as _Path

    from . import state as _st
    from . import tools as _toolkit
    if name in _SPILL_EXEMPT or not isinstance(result, str):
        return result
    if len(result) <= SPILL_CHARS or result.startswith(_toolkit.IMAGE_SENTINEL):
        return result
    ws = str(tctx.get("workspace") or "").strip()
    out = None
    if ws:
        try:
            cand = _Path(ws)
            if cand.is_dir():
                out = cand / ".rigma-results"
        except Exception:
            out = None
    if out is None:
        # No workspace to spill into: the home fallback still works, because the
        # default workspace IS the home directory — but it is a fallback now,
        # not the only case that ever worked.
        out = _st.rigma_home() / "results"
    try:
        out.mkdir(parents=True, exist_ok=True)
        chat = str(tctx.get("session_id") or "")
        path = _toolkit.spill_path(out, name, chat)
        path.write_text(result, encoding="utf-8", errors="replace")
        _prune_spills(out)
    except Exception:
        return _clip(result, SPILL_CHARS)      # spilling failed: fall back
    from . import db
    if chat and not db.is_live(chat):
        # deleted while its turn ran: nothing of it may stay on disk, and the
        # model is past caring about a path (review 2026-11)
        _toolkit.purge_spills(chat)
        return _clip(result, SPILL_CHARS)
    # A path RELATIVE to the workspace when we have one, so the model's read is
    # the workspace-confined kind that always works.
    shown = path
    if ws:
        try:
            shown = path.relative_to(_Path(ws).resolve())
        except Exception:
            shown = path
    return (f"(this {name} result was large — {len(result)} chars — so it was "
            f"saved to disk instead of flooding your context)\n"
            f"Full output: {shown}\n"
            f"Read more with: read_file path=\"{shown}\" offset=1 limit=800\n\n"
            f"Preview (first {SPILL_PREVIEW} chars):\n{result[:SPILL_PREVIEW]}")


_THINK_TAGS = ("think", "thinking", "reasoning", "thought")


def _strip_think(text: str) -> str:
    """Remove reasoning blocks that leak into normal content. Qwen3.6 emits
    <think>…</think>; when the server doesn't split it into reasoning_content it
    lands in the answer. Also handles an UNTERMINATED opening tag, which happens
    when generation is cut off mid-thought.

    Also strips ChatML thought blocks (<|im_start|>think ... <|im_end|>): some
    GGUF templates emit the raw control tokens as TEXT when the server doesn't
    recognise them, which puts the whole reasoning trace in the answer."""
    if not text or "<" not in text:
        return text
    text = re.sub(r"<\|im_start\|>\s*(?:think|thought)\b.*?(?:<\|im_end\|>|\Z)",
                  "", text, flags=re.S | re.I)
    for tag in _THINK_TAGS:
        text = re.sub(rf"<{tag}>.*?</{tag}>", "", text, flags=re.S | re.I)
        text = re.sub(rf"<{tag}>.*\Z", "", text, flags=re.S | re.I)
    return text.strip()


def _shape_log(entry: dict) -> None:
    """Structure-only turn diagnostics — roles, sizes, counts, sampler values,
    NEVER a character of message content. One JSON line per event, appended to
    ~/.rigma/logs/turn-shape.jsonl, so a silent-EOS turn can be diagnosed from
    its shape alone (live hunt 2026-07-21: every synthetic replay of the
    failing turn succeeded — the difference hides in the real payload, and
    the owner's words must stay unread)."""
    try:
        import time as _time
        d = st.rigma_home() / "logs"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "turn-shape.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(_time.time(), 3), **entry}) + "\n")
    except Exception:
        pass                      # diagnostics must never break a turn


def _clip(text: str, limit: int) -> str:
    """Trim long tool output, telling the model it was trimmed so it can narrow
    its next call instead of assuming it saw everything."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n…(trimmed at {limit} chars — narrow your query)"


# Compaction posts the WHOLE session as one non-streaming request, so the engine
# must prefill all of it before a single byte comes back. The timeout was a flat
# 120 seconds, which on the owner's machine (measured prefill 104 tok/s) buys
# about 12,500 tokens — while auto-compaction only fires at 0.92 * 65,536 =
# 60,293. The threshold was FIVE TIMES what the timeout could process, so
# compaction was only ever attempted on sessions guaranteed to time out: 33
# sessions, 0 digests, and a manual attempt that sat at "Compacting..." for two
# minutes and died. The existing tests never caught it because the fake upstream
# answers instantly.
#
# Derive it from the payload and the machine's own measured prefill instead.
COMPACT_MIN_TIMEOUT = 120.0    # a small session still gets a sane minimum
COMPACT_MAX_TIMEOUT = 3600.0   # ...and a wedged engine cannot hang forever
COMPACT_TIMEOUT_SAFETY = 2.0   # prefill estimates are estimates
_COMPACT_NEW_TOKENS = 1024     # rough size of a digest, for the generate leg
# Floors used when nothing has been measured yet. Deliberately pessimistic: the
# cost of guessing too high is a longer patience window, the cost of guessing
# too low is the bug above.
_ASSUMED_PP_TPS = 25.0
_ASSUMED_TG_TPS = 5.0


# Characters of session content per summarisation request. ~6K tokens, which at
# even a slow 25 tok/s prefill is a couple of minutes — small enough that any
# single call finishes, and small enough that the wait is reportable.
COMPACT_CHUNK_CHARS = 24_000


def message_chars(m: dict) -> int:
    """Size of one message, tolerating vision `parts` content."""
    c = m.get("content", "")
    if isinstance(c, str):
        return len(c)
    if isinstance(c, list):
        return sum(len(p.get("text", "")) if isinstance(p, dict) else 0
                   for p in c)
    return len(str(c or ""))


def compact_chunks(messages: list, budget: int = COMPACT_CHUNK_CHARS) -> list:
    """Split messages into groups that each fit one summarisation request.

    A message is never split — half a tool result summarises to nonsense — so a
    single oversized message travels alone rather than dragging its neighbours
    into a request that cannot complete. That case is not hypothetical: the
    owner's model wrote a 20,000-token chapter into ONE message.
    """
    out: list[list] = []
    cur: list = []
    size = 0
    for m in messages:
        n = message_chars(m)
        if cur and size + n > budget:
            out.append(cur)
            cur, size = [], 0
        cur.append(m)
        size += n
        if size >= budget:            # oversized single message: close it out
            out.append(cur)
            cur, size = [], 0
    if cur:
        out.append(cur)
    return out or [[]]


def compact_timeout(chars: int, pp_tps: float = 0.0,
                    tg_tps: float = 0.0) -> float:
    """How long to allow a compaction request, given how much it must read."""
    toks = max(1.0, chars / CHARS_PER_TOKEN)
    prefill = toks / max(1.0, pp_tps or _ASSUMED_PP_TPS)
    generate = _COMPACT_NEW_TOKENS / max(1.0, tg_tps or _ASSUMED_TG_TPS)
    want = (prefill + generate) * COMPACT_TIMEOUT_SAFETY
    return min(COMPACT_MAX_TIMEOUT, max(COMPACT_MIN_TIMEOUT, want))


def measured_rates() -> tuple[float, float]:
    """(prefill, decode) tok/s for the running combo, from calibration."""
    try:
        from . import state as st
        from .bench import calibration_entry, load_calibration
        s = st.read_state() or {}
        # R3-CAL-1: identity-aware, so a calibration measured on another GPU is
        # not reported as this machine's throughput. The legacy key is still read
        # for the machine that wrote it.
        _, entry = calibration_entry(load_calibration(), s.get("model") or "",
                                     s.get("quant") or "",
                                     s.get("backend") or "")
        m = (entry or {}).get("measured") or {}
        return float(m.get("pp_tps") or 0.0), float(m.get("tg_tps") or 0.0)
    except Exception:
        return 0.0, 0.0


def compact_budget(session: dict, engine_ctx: int) -> int:
    """Context budget to compact against: small for autonomous runs (their
    durable state lives on disk), the engine's full window for normal chats.
    Never above what the engine actually has."""
    if (session or {}).get("run_id"):
        return min(RUN_CTX_BUDGET, engine_ctx or RUN_CTX_BUDGET)
    return engine_ctx


def _spill_archive(sid: str, dropped: list) -> bool:
    """Append messages about to fall off the archive tail to an append-only
    jsonl. True when they are safely on disk.

    AUDIT F5: docs/audit-2026-09-04-full.md — the cap used to trim the front of
    the archive in the same statement that removed those messages from the live
    list, so a long session's earliest chapters stopped existing anywhere but a
    few hundred words of model-written summary. The cap itself is a write
    amplification guard for RUNS (a run compacts every few turns and
    re-serialises the whole row each time), so runs keep it — but the raw
    messages go to disk first. Appending is O(1) per message; nothing in the
    app reads this file back, it exists so nothing is unrecoverable.
    """
    if not dropped:
        return True
    try:
        # reuse sessions' own id guard rather than keeping a second copy of it:
        # a hostile id must not be able to name this file either
        path = sessions.archive_path(sid)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            for m in dropped:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        return True
    except Exception:
        _log.exception("archive spill failed for session %s", sid)
        return False


# Fields on a run that belong to whoever is watching it, not to the loop: the
# steer box, the pause button, and the question ask_user parked there.
_RUN_EXTERNAL_FIELDS = ("paused", "pending_question")


# Fields the end-of-turn session merge takes from the FRESHLY-STORED row rather
# than from this turn's snapshot — the session-side twin of the constant above.
#
# `update_session` (the PATCH endpoint) accepts every name in
# `sessions.MUTABLE_FIELDS`, so DERIVING this from that tuple is the point. The
# hand-written list it replaced had drifted from it and omitted use_tools,
# allow_code, workspace, auto_compact, max_tool_rounds, one_action, method and
# carry_reasoning — so turning code access OFF while a reply streamed was
# silently undone by the end-of-turn write (audit F53). Deriving it means the
# next field added to the PATCH surface is covered by construction.
#
# `messages` and `prefill` are excluded because the TURN owns them: messages is
# grafted by `reload_and_extend`, and a prefill is consumed exactly once, so a
# turn that used one must clear it even if the user set another meanwhile.
# `archive` and `title_source` are not offered by the PATCH body but both move
# during a turn (compaction, auto-titling), so the stored value wins for them.
_MERGE_FROM_STORE = tuple(
    k for k in sessions.MUTABLE_FIELDS if k not in ("messages", "prefill")
) + ("archive", "title_source")


def _save_run_merged(run: dict) -> None:
    """Save a run, keeping whatever landed on it while the loop was awaiting.

    AUDIT F15: docs/audit-2026-09-04-full.md — the loop loads the run at the
    top of an iteration, awaits a multi-second engine call, then writes that
    pre-await dict back wholesale. `inject_run` runs on the same event loop
    during that await: it loads fresh, appends to `steer_queue`, saves, and
    tells the user "queued". The loop then overwrote it, so guidance was
    confirmed and then discarded. Re-read and merge the externally owned
    fields; the queue merges by keeping what the store has and re-appending
    only entries this loop added (the loop never removes an entry without
    saving that removal immediately, so anything of ours the store has not
    seen is genuinely new).
    """
    from . import runs as _runs
    try:
        cur = _runs.load(run.get("id", "")) or {}
    except Exception:
        cur = {}
    if cur:
        stored_q = list(cur.get("steer_queue") or [])
        mine = list(run.get("steer_queue") or [])
        run["steer_queue"] = stored_q + [x for x in mine if x not in stored_q]
        for k in _RUN_EXTERNAL_FIELDS:
            if k in cur:
                run[k] = cur[k]
    _runs.save(run)


def _swallow_task_result(t) -> None:
    """Retrieve a task's result so a cancelled or failed task does not surface
    later as "Task exception was never retrieved" at GC."""
    if not t.cancelled():
        t.exception()          # retrieves it; never raises


def _abandon_tasks(tasks) -> None:
    """Cancel tasks the turn started and will never await.

    A client disconnect tears the SSE generator down with GeneratorExit /
    CancelledError, which the `if failed:` branch never sees — so every eagerly
    started tool task was left pending. Cancelling does not stop work already
    inside `asyncio.to_thread` (that is not interruptible); what it stops is the
    task still queued on the semaphore, the "Task was destroyed but it is
    pending" at shutdown, and above all an orphaned `delegate` sub-loop that
    kept posting to the engine's aux slot for up to 5 hops at 240s each after
    its consumer was gone (AUDIT F36).

    Synchronous on purpose: this runs in a `finally` that may be executing under
    GeneratorExit, where an `await` raises "async generator ignored
    GeneratorExit"."""
    for t in tasks:
        if not t.done():
            t.cancel()
        t.add_done_callback(_swallow_task_result)


async def _upstream_error(resp) -> str:
    body = await resp.aread()
    try:
        err = json.loads(body)["error"]
        return err["message"] if isinstance(err, dict) else str(err)
    except Exception:
        return (body.decode(errors="replace")[:200]
                or f"upstream HTTP {resp.status_code}")


_UI_FILES = {"app.js": "text/javascript", "md.js": "text/javascript",
             "store.js": "text/javascript", "panels.js": "text/javascript",
             "features.js": "text/javascript", "style.css": "text/css",
             "manifest.webmanifest": "application/manifest+json"}


def _ui_file(name: str) -> str:
    try:
        return resources.files("rigma").joinpath(f"data/ui/{name}").read_text(
            encoding="utf-8")
    except Exception:
        return _FALLBACK_HTML if name == "index.html" else ""


# ---- driving-message helpers -------------------------------------------
# Module scope, not nested in build_app, so the driving line is testable
# directly. NOT pure, despite appearances: _driving_message consumes one-shot
# queued state (steer_queue, _echoed_tool, _missing_artifacts, _draft_saved,
# _challenge_pending, force_completion) and persists the run after each
# consumption. Calling it is taking a turn — call it once per turn, and never
# from a read-only path like a status endpoint.
def _last_trace(session):
    for m in reversed((session or {}).get("messages", [])):
        # AUDIT F7: a `partial` is a turn that was cut off, and the run loop
        # has already taken its own branch for that turn (frozen -> retry). It
        # must not be read back as the NEXT turn's actions, or a cancelled
        # turn's tools would be logged and scored twice.
        if m.get("partial"):
            continue
        if m.get("role") == "assistant":
            return m.get("tool_trace", []) or []
    return []


# The workspace panel shows at most 200 entries. Scanning at most this many
# means a 100k-file folder costs ~2000 cached stats instead of a full listing
# plus an O(n log n) sort before the loop could break at 200 (14-1: 324 ms at
# 10 000 entries, on the event loop).
_WORKSPACE_SCAN_MAX = 2000


def _workspace_entries(root, cap: int = 200) -> list[dict]:
    """First `cap` non-dot entries of `root`, folders first, as plain dicts.

    Bounded BEFORE the sort — see `_WORKSPACE_SCAN_MAX`. Module scope so the
    bound is testable without driving the route.
    """
    found: list[dict] = []
    try:
        with os.scandir(root) as it:
            for e in it:
                if len(found) >= _WORKSPACE_SCAN_MAX:
                    break
                if e.name.startswith("."):
                    continue
                try:
                    is_dir = e.is_dir()
                    size = 0 if is_dir else e.stat().st_size
                except OSError:
                    continue
                found.append({"name": e.name, "dir": is_dir, "size": size})
    except OSError:
        return []
    found.sort(key=lambda x: (not x["dir"], x["name"].lower()))
    return found[:cap]


async def _recall_memories(rows: list, query: str, workspace: str = "") -> list:
    """Memory recall off the event loop (14-10).

    `memory.retrieve` runs a synchronous embedding forward pass, and on its
    first call constructs the fastembed model from disk. That is a multi-second
    stall if it happens on the loop that carries every SSE stream, so it goes to
    a worker thread.
    """
    from . import memory as _mem
    return await asyncio.to_thread(_mem.retrieve, rows, query,
                                   workspace=workspace)


async def _warm_memory_embedder() -> None:
    """Load the optional embedding model once, on a worker thread, at startup.

    Otherwise the first per-step recall of a run pays the model load inside a
    turn. Best-effort: fastembed is optional and its absence is a supported
    (lexical-only) mode, so a failure here changes nothing.
    """
    try:
        from . import memory as _mem
        await asyncio.to_thread(_mem.get_embedder)
    except Exception:
        _log.exception("memory: embedder warm-up failed")


# R3-CHAT-2: how many consecutive rounds may request the SAME tool calls with the
# SAME arguments before the turn is stopped. The round cap is a runaway BACKSTOP
# (1000), not a detector, so a model stuck in a loop used to run to it — a thousand
# round trips, each re-prefilling the whole transcript. Four is past any legitimate
# retry: a tool that genuinely needs calling again after its result usually gets
# different arguments, and a retry after a transient failure is normally one or two.
_REPEAT_CALL_LIMIT = 4
_QUIET_NUDGE_LIMIT = 2


def _round_cap(session: dict) -> int:
    """Per-turn tool-round budget. The session default became 1000 (a
    runaway backstop, not a leash) but the old inline clamp still cut it to
    100 — the ceiling now honours the stored value up to the backstop."""
    try:
        return max(1, min(int(session.get("max_tool_rounds") or 1000), 1000))
    except (TypeError, ValueError):
        return 1000


def _turn_sig(trace):
    return tuple(sorted(
        (t.get("name", ""), json.dumps(t.get("args", {}), sort_keys=True,
                                       default=str)) for t in trace))


def call_ok(entry: dict) -> bool:
    """Did this tool call succeed?

    A chat trace entry used to be {name, args, result} while a run action is
    {tool, args, ok, ts}, so anything reading tool history written against the
    run shape saw `entry.get("ok", True)` on a chat entry and concluded every
    call had succeeded. Nine places re-derived the answer by string-matching the
    result text instead — the same fact spelled nine ways, each free to drift.

    Prefers the flag the entry recorded. Falls back to the string check for
    entries written before the flag existed, so sessions already on disk keep
    working. The fallback is also wrong in a way the flag is not: a SUCCESSFUL
    result that happens to begin with "error" — grep matching a log line,
    read_file on a stack trace — read as a failure everywhere.
    """
    got = entry.get("ok")
    if got is not None:
        return bool(got)
    return not str(entry.get("result", "")).startswith("error")

def _dynamic_line(trace):
    if not trace:
        return "Take a concrete action now — call a tool to advance the plan."
    errs = [t for t in trace if not call_ok(t)]
    if errs and len(errs) == len(trace):
        return (f"Your last tool call failed: {str(errs[-1].get('result',''))[:160]}. "
                "Read that error and change your approach — different "
                "arguments, or a different tool. Do NOT reply with text "
                "only; keep using tools, but diagnose before retrying.")
    names = ", ".join(dict.fromkeys(t.get("name", "") for t in trace))
    return f"Last step used {names}. Do the next step in your plan."

def _driving_message(run, session):
    from . import runs as _runs
    rid = run["id"]
    if run.get("steer_queue"):
        note = run["steer_queue"].pop(0)
        _runs.save(run)
        return "USER GUIDANCE — follow this now: " + str(note)
    echoed = run.pop("_echoed_tool", "")
    if echoed:
        # Escalate on repeat. Watched live 2026-07-20: this correction was sent
        # verbatim twice and the model emitted the bare name both times. A
        # nudge that has already failed once will not work by being repeated —
        # repeating it IS the loop. The second form stops asking for the same
        # tool at all, because the model is usually stuck on a token path the
        # grammar blocks; any other tool breaks the deadlock.
        run["_echo_streak"] = run.get("_echo_streak", 0) + 1
        streak = run["_echo_streak"]
        _runs.save(run)
        if streak == 1:
            return (f"You wrote \"{echoed}\" as TEXT. That is not a tool call — "
                    "nothing ran, and the turn was wasted. Emit an actual "
                    f"{echoed} tool call now (the arguments may be empty). "
                    "Never type a tool's name into your reply.")
        return (f"Still text, not a tool call — {streak} turns wasted. STOP "
                f"trying to call {echoed}.\n"
                "Call a DIFFERENT tool this turn: read_file, find_files or "
                "write_file. Any real tool call is better than another attempt "
                f"at {echoed}.")
    if "_echo_streak" in run:          # it recovered — reset
        run.pop("_echo_streak", None)
        _runs.save(run)
    miss = run.pop("_missing_artifacts", None)
    if miss:
        _runs.save(run)
        listed = "\n".join("  - " + m for m in miss)
        return ("You called task_complete, but the deliverables are NOT on "
                "disk:\n" + listed +
                "\nA file you did not write does not exist, no matter what "
                "you concluded. Write the missing file(s) now with "
                "write_file, then call task_complete again.")
    saved = run.pop("_draft_saved", "")
    if saved:
        _runs.save(run)
        return ("Your last reply was PROSE. In this mode a reply reaches "
                "nobody — only files persist. I saved that text to "
                f"{saved} so it isn't lost.\n"
                "From now on put every deliverable in a file with "
                "write_file(path=..., content=...). Continue the mission "
                "from where that draft stopped — do not start over.")
    if run.pop("_challenge_pending", False):
        _runs.save(run)
        pend = _runs.pending_tasks(rid)
        step = (f"#{pend[0]['id']} {pend[0]['text']}" if pend else "the mission")
        return ("You called task_complete, but the plan still has "
                f"{len(pend)} step(s) open. Do NOT claim completion yet.\n"
                f"Do this now: {step}\n"
                "If that step is genuinely already done, mark it with "
                "manage_plan(action='complete', id=N) — with evidence you "
                "actually produced, not an assumption. If it cannot be done, "
                "say what blocked you.")
    if run.get("force_completion"):
        run["force_completion"] = False
        _runs.save(run)
        return ("You have stopped making progress. DECIDE NOW:\n"
                "• If the ENTIRE mission is complete, call "
                "task_complete(summary='…') THIS TURN.\n"
                "• If it is NOT complete, take the next concrete action with a "
                "tool.\nDo not narrate or repeat yourself — act. This is your "
                "last chance before the run is marked incomplete.")
    if run.get("_verify_pending"):
        return ("You called task_complete. Before this run can end you MUST "
                "VERIFY: use tools (read_file / find_files / run_shell) to "
                "confirm EVERY plan item is actually done. If anything is "
                "missing, finish it. Only then call task_complete again.")
    if run.get("iteration", 0) == 0:
        # Ask the model to build a plan ONLY when there is no plan. The mission
        # compiler usually already produced one, and telling the model "do NOT
        # execute yet, add steps" while a compiled plan sits ready is a direct
        # contradiction — live run #2 (2026-07-20) obeyed it to the letter:
        # added duplicate steps, listed them, completed one of its own
        # additions, and stalled having done nothing but bookkeeping. The fake
        # engine never caught this because its compile always falls back to an
        # empty plan, making this branch look correct in every test.
        d0, tot0 = _runs.plan_counts(rid)
        if tot0 == 0:
            return ("New mission — do NOT execute yet. First call manage_plan("
                    "action='add', task='…') 3–5 times to break the mission "
                    "into concrete, verifiable steps. Then start working "
                    "through them.")
    nxt = _runs.next_pending(rid)
    last = _last_trace(session)
    # EVERY step is done. There is no "next step" to order, and the old code
    # interpolated a placeholder into "Do this now: {}" — commanding the model
    # to perform a step that does not exist. Watched live 2026-07-20: it
    # invented a step #4 via manage_plan purely to have something to obey, and
    # was then scolded for inventing it. Nothing below here is coherent without
    # a pending step, so finishing is the only instruction worth giving.
    if not nxt:
        return ("Every plan step is marked done. Do NOT start new work and do "
                "NOT add plan steps.\n"
                "VERIFY the deliverables exist (read_file / find_files), then "
                "call task_complete(summary='…'). If verification shows "
                "something is genuinely missing, write that file now.")
    # called it but didn't do it: name the gap instead of a generic nudge
    if last and all(t.get("name") in _BOOKKEEPING_TOOLS for t in last):
        return ("You updated your plan/log but produced NOTHING. Describing "
                "what you will do is not doing it. RIGHT NOW, in this turn, "
                "perform the actual work with a real tool (write_file / "
                "run_python / read_file / view_images) and produce the "
                "artifact. Do not touch manage_plan until the work exists. "
                f"Continue with: {nxt}")
    base = _dynamic_line(last)
    if run.get("iteration", 0) % K_REMIND == 0:
        # Periodic checkpoint. Deliberately does NOT restate the mission:
        # it is already pinned in the system prompt every single turn, and
        # re-injecting it as a user message reads to a small model like a
        # NEW instruction — it restarts from phase 1 (owner hit exactly
        # this). Anchor on what is DONE + the ONE next step instead.
        done = _runs.done_summary(rid)
        return ("CHECKPOINT — you are MID-RUN. Do NOT start over and do NOT "
                "redo finished work.\n"
                + (f"Already done: {done}\n" if done else "")
                + f"Your next step: {nxt}\n" + base)
    # The routine turn: STATUS, not an order. This arrives as a role=user
    # message every single turn, and an imperative there is indistinguishable
    # from the human typing a new command — recency bias makes the model read
    # "Do this now: #1" as *start* step 1 and restart finished work (the
    # reinjection trap; watched live 2026-07-20).
    #
    # So: no imperative mood, nothing addressed to "you". There is no
    # instruction here to restart FROM. Real interruptions — steering, missing
    # artifacts, failed verification — stay imperative above, because those are
    # events rather than status and should read as interruptions.
    #
    # Position is deliberately unchanged (appended last). Appending leaves the
    # cached prompt prefix intact; moving per-turn state into the pinned system
    # block would invalidate the whole KV cache every turn.
    #
    # Still no mission restatement and still no protocol rules: both are in the
    # cached system prompt, and repeating them gave the model something to
    # reason ABOUT instead of act on.
    d, tot = _runs.plan_counts(rid)
    lines = ["### RUN STATE", f"step: {d + 1} of {tot}", f"next: {nxt}"]
    if last:
        names = ", ".join(dict.fromkeys(t.get("name", "") for t in last))
        lines.append(f"last action: {names}")
    else:
        # Escalation, not a fixture: pure status risks "agency collapse" — a
        # sub-40B model reading telemetry with no mandate can settle into
        # narrating the status instead of acting on it. But putting a protocol
        # imperative here EVERY turn is the 2026-07-19 narration bug ("Emit
        # ONE tool call" became the thing it reasoned about). So the push line
        # exists only on the turn after the model produced no tool call:
        # passive while it acts, directive the moment it stops.
        lines.append("no tool ran last turn — call one now to continue")
    return "\n".join(lines)


class _RestoreStageError(RuntimeError):
    """A restore apply step failed. `stage` is the section to name to the client
    ("settings", "methods", "memory") — A11/R3-3: the old code answered a bare
    500 and the client could not tell how far the restore got."""

    def __init__(self, stage: str, detail: str):
        super().__init__(detail)
        self.stage = stage


def _snapshot_store(path) -> bytes | None:
    """The exact bytes of `path`, or None when it does not exist yet."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _snapshot_stores(targets: list[tuple[str, object]]) -> list:
    """The undo log for a restore: (label, path, prior-bytes-or-None) per file."""
    return [(label, path, _snapshot_store(path)) for label, path in targets]


def _restore_snapshot(path, data: bytes | None) -> None:
    """Put `data` back at `path`, or remove a file that was not there.

    `atomic_write_bytes`, not `atomic_write_text`: the bytes must come back
    EXACTLY as they were (see that helper on the line-ending trap)."""
    if data is None:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        return
    atomic_write_bytes(path, data)


def _rollback_stores(prior: list) -> list[str]:
    """Replay an undo log. Returns the labels whose write-back itself failed —
    the rollback is best-effort, because the same full disk that failed the
    restore can fail the restore OF the old bytes.

    A11 nit: the catch is `Exception`, not `OSError`. A write-back can fail with
    something that is not an OSError — a validation error, a TypeError from a
    malformed snapshot — and catching only OSError let that escape and SKIP every
    remaining file, turning one bad write-back into a half-applied store. The
    remaining files are attempted either way; the failure is reported, not raised.
    """
    failed: list[str] = []
    for label, path, data in reversed(prior):
        try:
            _restore_snapshot(path, data)
        except Exception:
            failed.append(label)
    return failed


class _RestoreFailed(RuntimeError):
    """The apply region failed. `str(e)` is the client-facing detail.

    Distinct from `_RestoreStageError` so `_apply_restore` can raise the
    FINISHED message (stage named, rollback outcome appended) and the route
    only has to answer it.
    """


# --- ODR-4: the on-disk restore-undo journal ---------------------------------
# The in-memory undo log above dies with the process. A kill/console close
# between the stale-method deletes and memory's `os.replace` left a mixed store
# that nothing could repair, and methods created after the backup were in
# neither the backup nor any on-disk copy. So the SAME prior bytes are also
# journaled to `~/.rigma/restore-undo/` BEFORE the apply begins, and a boot step
# replays (rolls back) and clears the journal. This is STATE, read only by the
# boot step: no route returns it and no model-facing tool can read it (the
# state-dir denylist already covers `rigma_home()`).
_RESTORE_UNDO_VERSION = 1


def _restore_undo_dir() -> Path:
    """The journal directory under the REAL `rigma_home()` (env-overridable in
    tests, like every other store)."""
    return runtime.rigma_home() / "restore-undo"


def _write_restore_undo(prior: list) -> None:
    """Persist the undo log before the apply, so a crash can be recovered.

    Data files first, then the manifest ATOMICALLY. A crash while journaling
    therefore leaves either no manifest (nothing was applied yet, so the boot
    step correctly does nothing) or a complete one. The manifest is written
    last on purpose: a manifest with no `committed` flag is a restore that was
    still IN FLIGHT when the process died.
    """
    d = _restore_undo_dir()
    d.mkdir(parents=True, exist_ok=True)
    entries = []
    for i, (label, path, data) in enumerate(prior):
        name = f"{i:04d}.bin"
        if data is not None:
            atomic_write_bytes(d / name, data)
        entries.append({"label": str(label), "path": str(path),
                        "existed": data is not None, "file": name})
    atomic_write_json(d / "manifest.json",
                      {"version": _RESTORE_UNDO_VERSION, "entries": entries})


def _clear_restore_undo() -> None:
    """Drop the journal. The whole directory goes: a stale data file is litter
    that the next boot must not mistake for an unfinished restore."""
    shutil.rmtree(_restore_undo_dir(), ignore_errors=True)


def _mark_restore_undo_committed() -> None:
    """Record that the restore COMMITTED, before the best-effort clear.

    E1: the journal used to be spent only by deleting the directory, so a kill
    between the commit and the clear — the exact crash class this feature
    exists for — or a silent `rmtree` failure made the next boot roll back a
    restore that had already been applied: the UNSAFE direction. Rewriting the
    manifest with `committed: true` is the durable commit record; the boot step
    treats a committed journal as DISCARD.

    Never raises: the apply already committed, and a failed marker must not be
    reported as a failed restore. If the manifest cannot be rewritten, unlink
    it — a missing manifest also means "nothing to replay". If even that
    fails the journal stays uncommitted and the boot step will roll back; that
    is logged, not hidden.
    """
    d = _restore_undo_dir()
    manifest_path = d / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            return
        manifest["committed"] = True
        atomic_write_json(manifest_path, manifest)
        return
    except Exception:
        pass
    try:
        manifest_path.unlink()
    except OSError:
        _log.exception("restore-undo: could not record the commit marker in %s",
                       d)


def _replay_restore_undo() -> None:
    """Boot step: roll back an interrupted restore, then clear the journal.

    A journal whose manifest carries `committed: true` belongs to a restore
    that finished applying — the only thing that did not happen is the clear —
    so it is DISCARDED, never replayed. Only an uncommitted journal (a restore
    killed while still applying) is rolled back.

    Best-effort and it never raises — a recovery that cannot write must not
    stop the server from booting. If any write-back fails the journal is KEPT
    for the next boot rather than deleted, so the undo is not thrown away.
    Entries are replayed in reverse, mirroring `_rollback_stores`.
    """
    d = _restore_undo_dir()
    try:
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, ValueError):
        return
    if isinstance(manifest, dict) and manifest.get("committed"):
        _clear_restore_undo()
        return
    entries = manifest.get("entries") if isinstance(manifest, dict) else None
    if not isinstance(entries, list):
        return
    ok = True
    for e in reversed(entries):
        try:
            path = Path(str(e["path"]))
            if e.get("existed"):
                atomic_write_bytes(path, (d / str(e["file"])).read_bytes())
            else:
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
        except Exception:
            ok = False
            _log.exception("restore-undo: could not roll back %s", e.get("path"))
    if ok:
        _clear_restore_undo()


def _apply_restore(store, targets, patch, normalized, rows):
    """Apply every section of a restore, rolling back on failure.

    A11c: the WHOLE snapshot -> apply -> rollback region runs under
    `store.locked()`, because the route used to snapshot and roll back the
    memory section outside any lock — only the apply write took `_xlock` — so a
    memory committed between the snapshot and the rollback was silently
    reverted by the rollback.

    It runs in ONE worker thread on purpose. `_xlock` is re-entrant within a
    thread, so the nested `_xlock` inside `store.restore`/`_write_all`
    re-enters; had the caller held the lock on the event-loop thread while
    this ran in a worker, the worker's `restore` would block on a lock its own
    caller owns — a deadlock. Hence the region is restructured into one thread
    rather than the lock simply being added.

    `_snapshot_stores` is inside the lock too: its memory entry is the bytes
    the rollback writes back, so it must be the bytes as of the region's start.

    OD-15 (option 1): this is a TRUE replace, not a merge. Memory was always
    replaced; settings and methods were not. `app_settings.save` merges key by
    key and `methods.save_user` deletes nothing, so anything created after the
    backup survived the restore and the store never came back to the file's
    state. Now settings are written with `app_settings.replace` (every key the
    document omits returns to its default) and every user method the document
    does not name is deleted through `methods.delete_user`. The stale methods
    are resolved BEFORE the snapshot and added to the undo log, because the
    delete is the one step here that removes data the restore did not write.

    ODR-5: every method id this writes or deletes also loses its macro trust
    (`macros.forget_method`), because `macro_trust.json` is keyed by method id
    and outlives the method file — a replaced macro must not inherit the old
    decision, and a deleted method must not leave a live one behind.
    """
    from . import app_settings
    from . import macros
    from . import methods as _methods
    # ODR-8: the writers' lock is OUTERMOST, then the store's `_xlock`. No path
    # takes them in the other order and no memory writer takes WRITER_LOCK, so
    # the order is acyclic — see rigma.writelock. Held for the whole region so a
    # save cannot land between the snapshot and the rollback.
    with writelock.WRITER_LOCK, store.locked():
        # OD-15: the deletion set is part of the transaction. Resolve it (and
        # its paths) before the snapshot so the rollback has the bytes. A file
        # whose id cannot name it (a hand-edited `con.json`) is left alone:
        # `delete_user` refuses it too, so there is no honest way to remove it.
        keep = {full.get("id") for full in normalized}
        stale: list[tuple[str, object]] = []
        stale_ids: list[str] = []
        for m in _methods.user_methods():
            mid = m.get("id")
            if mid in keep:
                continue
            try:
                p = _methods._method_file(mid)
            except _methods.MethodIdError:
                continue
            stale.append((f"method {mid}", p))
            stale_ids.append(mid)
        targets = list(targets) + stale
        try:
            prior = _snapshot_stores(targets)
        except OSError as e:
            raise _RestoreFailed(f"restore failed at staging: {e}") from e
        # ODR-4: journal the undo log to disk BEFORE the first write. A kill
        # from here on is recoverable by `_replay_restore_undo` at the next
        # boot; without this the prior bytes lived only in `prior`.
        try:
            _write_restore_undo(prior)
        except OSError as e:
            raise _RestoreFailed(f"restore failed at staging: {e}") from e
        try:
            # Always write, even for `settings: {}`: a true replace means the
            # keys the document omits are reset, and a merge-save of nothing
            # would leave the pre-restore values in place.
            try:
                app_settings.replace(patch)
            except Exception as e:
                raise _RestoreStageError("settings", str(e)) from e
            # ODR-5: trust is keyed `method_id:macro_id` and deliberately lives
            # outside the method file, so replacing a method's macros — or
            # deleting the method — must drop the old "Always allow" too, or a
            # backup from another machine could swap in a `write_file` step
            # that runs unconfirmed. Clear it BEFORE the first method write so
            # there is no window in which a rewritten macro is still trusted.
            # A rollback puts the method BYTES back but leaves trust cleared:
            # losing a confirmation is the safe direction to fail in.
            try:
                for full in normalized:
                    mid = full.get("id")
                    if mid is not None:
                        macros.forget_method(mid)
                for mid in stale_ids:
                    macros.forget_method(mid)
            except Exception as e:
                raise _RestoreStageError("trust", str(e)) from e
            for full in normalized:
                try:
                    _, errs = _methods.save_user(full)
                except Exception as e:
                    raise _RestoreStageError(
                        "methods", f"method {full.get('id')}: {e}") from e
                if errs:      # validated above, so this is a disk/permission fault
                    raise _RestoreStageError(
                        "methods", f"method {full.get('id')}: "
                                   + "; ".join(errs))
            for mid in stale_ids:
                try:
                    # A False here is "already gone", which is the state the
                    # restore wanted; only an exception is a failure.
                    _methods.delete_user(mid)
                except Exception as e:
                    raise _RestoreStageError(
                        "methods", f"method {mid}: {e}") from e
            before = len(store.all())
            try:
                after = store.restore(rows)
            except Exception as e:
                raise _RestoreStageError("memory", str(e)) from e
        except _RestoreStageError as e:
            # A11c: memory is the LAST write, so a failure in an earlier section
            # leaves the store untouched and there is nothing to put back. The
            # old rollback reverted it anyway — replaying an up-front snapshot of
            # a file no writer had touched — which is how a memory committed
            # during the region was destroyed even before the lock was added.
            # Only a failure IN the memory stage can have changed the store.
            undo = prior if e.stage == "memory" else [
                entry for entry in prior if entry[0] != "memory"]
            failed = _rollback_stores(undo)
            # ODR-4: the in-memory rollback ran. If it fully succeeded the
            # on-disk journal is spent, so drop it; if it failed, KEEP it for
            # the boot step to retry rather than discard the only copy of the
            # prior bytes.
            if not failed:
                _clear_restore_undo()
            detail = f"restore failed at {e.stage}: {e}"
            if failed:
                detail += ("; rollback of " + ", ".join(failed)
                           + " failed — the store may be left part-applied")
            raise _RestoreFailed(detail) from e
        # E1: record the commit durably BEFORE the best-effort clear. If the
        # process dies in the gap, or `rmtree` fails silently, the next boot
        # must DISCARD this journal, not roll a committed restore back.
        _mark_restore_undo_committed()
        # ODR-4: the apply committed, so the journal is spent. Cleared INSIDE
        # the locked region on purpose: releasing the lock first would let a
        # second restore write its own journal in the gap and this clear would
        # delete THAT journal, destroying the second restore's only undo copy.
        _clear_restore_undo()
    # ODR-7: the caller's response names the ids the restore actually deleted,
    # so the confirmation can say what it removed instead of only what it wrote.
    return before, after, stale_ids


def build_app(upstream_port: int, default_prompt: str | None = None,
              registry=None, host: str = "127.0.0.1") -> FastAPI:

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        """Startup/shutdown. Replaces @app.on_event, which FastAPI deprecated.

        The remaining steps are defined further down this function, beside the
        state each one touches; names in a closure resolve when the closure
        RUNS, and lifespan runs long after build_app has returned, so they are
        all bound by then. `_reconcile_orphaned_runs` is module-level so a test
        can drive a boot without starting the app."""
        # DR1-residual: pass the runs a live task is driving so the sweep can
        # never reconcile a run that is actually being driven (empty at boot).
        _reconcile_orphaned_runs(
            driven_ids={rid for rid, t in _run_tasks.items() if not t.done()})
        # ODR-4: an interrupted restore left an on-disk undo journal. Roll it
        # back before any store is read, or the boot sees a mixed store.
        _replay_restore_undo()
        if os.environ.get("RIGMA_MEMORY") != "0":
            # 14-10: the embedding model load must never land inside a turn
            await _warm_memory_embedder()
        keepalive = _start_keepalive()
        try:
            yield
        finally:
            # every step guarded: one failing teardown must not skip the rest
            if keepalive is not None:
                keepalive.cancel()
            try:
                await _stop_run_tasks()
            except Exception:
                _log.exception("shutdown: run-task teardown failed")
            # AUDIT F31: the shutdown hooks cancelled run loops and stopped MCP
            # servers but never touched the children start_job detached, so
            # every restart could leave one holding the GPU the next run needs.
            try:
                from . import tools as _tk
                _tk.kill_all_jobs()
            except Exception:
                _log.exception("shutdown: background-job teardown failed")
            _stop_mcp()

    app = FastAPI(title="rigma", docs_url=None, redoc_url=None,
                  lifespan=_lifespan)
    # AUDIT F39: see LocalOriginGuard. `host` is the UI's bind address.
    app.add_middleware(LocalOriginGuard, off_loopback=not _is_local_host(host))
    base = f"http://127.0.0.1:{upstream_port}"
    client = httpx.AsyncClient(base_url=base, timeout=httpx.Timeout(600.0))
    # One breaker for the engine endpoint this process talks to. A sustained
    # outage (the engine crashed, the port is held by a corpse) would otherwise
    # cost every concurrent turn its own full retry budget, and the retries are
    # themselves load on the thing trying to come back. Per-process, not global:
    # a breaker shared across ports would let one dead engine close the circuit
    # for a live one.
    engine_breaker = _res.CircuitBreaker(threshold=3, cooldown=15.0,
                                         max_cooldown=120.0)
    ingest_state = {"busy": False, "error": ""}
    ingest_tasks: set = set()
    telemetry = {"tg": None}   # last observed decode speed, for the verdict
    switch_lock = threading.Lock()
    activity = {"last": 0.0}   # last inference request, for idle auto-unload
    pull_samples = {}          # file -> (time, bytes) for download-rate calc

    def _now() -> float:
        import time
        return time.time()

    def _bump_stats(timings: dict) -> None:
        """Lifetime odometer: total tokens + turns, persisted to ~/.rigma.

        IMP-7: also counts TURNS per model and stamps when each was last used.
        The meter answers "which model is costing me", which lifetime totals
        cannot, and it records them HERE rather than recomputing them from the
        session store — the odometer is the one place a completed turn is
        already counted, including turns that ran before this build.
        """
        n = timings.get("predicted_n") or 0
        if not n:
            return
        try:
            f = st.rigma_home() / "stats.json"
            cur = {}
            if f.exists():
                cur = json.loads(f.read_text(encoding="utf-8"))
            cur["total_tokens"] = int(cur.get("total_tokens", 0)) + int(n)
            cur["total_turns"] = int(cur.get("total_turns", 0)) + 1
            model = (st.read_state() or {}).get("model", "")
            by = cur.setdefault("by_model", {})
            by[model] = int(by.get(model, 0)) + int(n)
            turns = cur.setdefault("by_model_turns", {})
            turns[model] = int(turns.get(model, 0)) + 1
            cur.setdefault("last_used", {})[model] = _now()
            # R3-STORE-10: fixed temp name -> unique temp + retried replace.
            # Usage stats are written per turn and several turns can finish at
            # once, which is exactly when a shared `usage.tmp` collides.
            atomic_write_json(f, cur)
        except Exception:
            pass   # stats are best-effort; never break a turn

    async def _ensure_loaded() -> None:
        """Auto-reload the engine if it was idle-unloaded (Ollama parity).

        Waits out an in-progress unload/switch instead of racing a request
        straight into a dying engine — the lock is only ever held for the
        seconds of a kill/launch."""
        from . import server_ops
        for _ in range(60):        # up to ~30s: covers a graceful kill + relaunch
            s = st.read_state()
            if s is None:
                return
            if not s.get("unloaded"):
                # a concurrent op may still hold the lock mid-relaunch; wait
                if switch_lock.acquire(blocking=False):
                    switch_lock.release()
                    return
                await asyncio.sleep(0.5)
                continue
            if switch_lock.acquire(blocking=False):
                try:
                    await asyncio.to_thread(server_ops.perform_load, registry)
                except Exception:
                    pass   # reload failed; the turn will surface its own error
                finally:
                    switch_lock.release()
                return
            await asyncio.sleep(0.5)   # someone else is switching; let them

    def _default_prompt() -> str:
        if default_prompt is not None:
            return default_prompt
        try:
            return sessions.default_prompt()
        except Exception:
            return ""

    def _model_defaults() -> dict:
        """Model-card sampling for the running model (weakest param layer)."""
        try:
            from .registry import Registry
            reg = registry if registry is not None else Registry.load()
            return reg.models[(st.read_state() or {}).get("model", "")
                              ].default_params
        except Exception:
            return {}

    @app.get("/", response_class=HTMLResponse)
    async def root():
        # no-store: llama-server's own webui once bound this port on a user
        # machine and the browser kept serving its cached SPA long after —
        # never let any UI (ours included) outlive its server via cache.
        #
        # Owner call 2026-07-21: v2 is the front door as soon as its dist
        # exists; the complete legacy UI stays one click away at /rizz until
        # v2 reaches parity. A source checkout without a built dist still
        # gets the legacy UI here, so nothing can dead-end.
        try:
            v2 = resources.files("rigma").joinpath(
                "data/ui_v2/index.html").read_text(encoding="utf-8")
            return HTMLResponse(v2, headers=_NO_STORE)
        except Exception:
            return HTMLResponse(_ui_file("index.html"), headers=_NO_STORE)

    @app.get("/rizz", response_class=HTMLResponse)
    async def rizz():
        """The legacy UI, in full — the escape hatch if v2 misbehaves."""
        return HTMLResponse(_ui_file("index.html"), headers=_NO_STORE)

    # ---- /v2: the parallel next-gen UI (docs/design/UI-REWORK-PLAN.md) ----
    # Built by frontend-v2/ (Vite) into data/ui_v2 and committed, so the pip
    # wheel ships it and the user's machine never needs Node. `/` serves this
    # (the cutover happened); /v2 and /rizz stay as direct routes to each UI.
    # AUDIT F62: this comment said the legacy UI at / "stays the daily driver
    # until parity", which stopped being true when `root()` was switched to v2.
    _V2_MIME = {".html": "text/html", ".js": "text/javascript",
                ".css": "text/css", ".svg": "image/svg+xml",
                ".map": "application/json", ".woff2": "font/woff2"}

    def _v2_file(rel: str):
        base = resources.files("rigma").joinpath("data/ui_v2")
        # resolve + prefix check: path traversal must die here
        try:
            f = base.joinpath(rel)
            data = f.read_bytes()
        except Exception:
            return None
        import pathlib as _pl
        ext = _pl.PurePosixPath(rel).suffix.lower()
        return data, _V2_MIME.get(ext, "application/octet-stream")

    @app.get("/v2")
    @app.get("/v2/")
    async def v2_root():
        hit = _v2_file("index.html")
        if hit is None:
            return HTMLResponse(
                "<h1>v2 UI not built</h1><p>run `npm run build` in "
                "frontend-v2/ — the legacy UI at <a href='/rizz'>/rizz</a> is "
                "unaffected.</p>", status_code=503)
        return Response(hit[0], media_type=hit[1], headers=_NO_STORE)

    @app.get("/v2/assets/{name}")
    async def v2_asset(name: str):
        if "/" in name or "\\" in name or ".." in name:
            return JSONResponse({"error": "not found"}, status_code=404)
        hit = _v2_file(f"assets/{name}")
        if hit is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        # hashed filenames: cache forever, invalidation is a new hash
        return Response(hit[0], media_type=hit[1],
                        headers={"cache-control":
                                 "public, max-age=31536000, immutable"})

    @app.get("/ui/{name}")
    async def ui_asset(name: str):
        if name not in _UI_FILES:
            return JSONResponse({"error": "not found"}, status_code=404,
                                headers=_NO_STORE)
        return Response(_ui_file(name), media_type=_UI_FILES[name],
                        headers=_NO_STORE)

    @app.get("/api/status")
    async def status():
        s = st.server_running()
        if s is None:
            calib = server_ops.read_calib_marker()
            if calib:
                return {"calibrating": calib, "unloaded": False}
            return JSONResponse({"error": "not running"}, status_code=404)
        caps: list = []
        try:
            from .registry import Registry
            reg = registry if registry is not None else Registry.load()
            caps = reg.models[s["model"]].capabilities
        except Exception:
            pass
        return {**{k: s[k] for k in ("model", "quant", "public_port", "started_at")},
                "ctx": s.get("ctx", 0), "capabilities": caps,
                "unloaded": bool(s.get("unloaded")),
                "calibrating": server_ops.read_calib_marker(),
                "default_system_prompt": _default_prompt()}

    @app.get("/api/sessions")
    async def list_sessions():
        # file scans block the loop with many/large chats — thread them
        rows = await asyncio.to_thread(sessions.list_sessions)
        # D3a: a reloaded chat must be able to tell "still streaming" from
        # "interrupted", or it renders the last checkpoint's "this reply was
        # interrupted" notice over a turn that is still running.
        for r in rows:
            r["streaming"] = r.get("id") in _streaming
        # AUDIT 03-5: the run's "🤖 …" chat is not a chat the owner can type
        # into while the run drives it, so it must not appear as an ordinary
        # writable row in the rail. Only the ACTIVE run is hidden: once a run
        # ends its session is history and belongs back in the list.
        try:
            from . import runs as _runs
            a = await asyncio.to_thread(_runs.active)
            if a and a.get("session_id"):
                rows = [r for r in rows if r.get("id") != a["session_id"]]
        except Exception:
            pass          # the rail must never fail on a run-store hiccup
        return rows

    @app.post("/api/sessions")
    async def create_session(body: dict | None = None):
        body = dict(body or {})
        try:
            sessions.validate_field_types(body)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        # ODR-9: `sessions.create` builds the write-allowlist seed, which runs
        # `json_extract` over EVERY stored session body. On the loop that
        # stalls every live stream while "New chat" is answered, so the whole
        # create runs in a worker thread like the other store scans above.
        return await asyncio.to_thread(
            sessions.create, title=body.get("title", "New chat"),
            system_prompt=body.get("system_prompt", ""))

    @app.get("/api/sessions/search")
    async def search_sessions(q: str = ""):
        return await asyncio.to_thread(sessions.search, q)

    @app.get("/api/sessions/{sid}/workspace")
    async def session_workspace(sid: str):
        """The chat's workspace folder, listed — so the user can SEE what the
        model's file tools can touch. Names and sizes only, never contents."""
        s = await asyncio.to_thread(sessions.load, sid)
        if s is None:
            return JSONResponse({"error": "no such session"}, status_code=404)
        ws = str(s.get("workspace") or "").strip()
        if not ws:
            return {"path": "", "entries": []}
        import pathlib as _pl
        root = _pl.Path(ws)
        if not root.is_dir():
            return {"path": ws, "entries": [], "missing": True}
        # 14-1: the listing is bounded before it sorts, and the whole scan runs
        # off the loop — it used to stat every entry and sort them all on the
        # event loop before it could break at 200.
        return {"path": ws,
                "entries": await asyncio.to_thread(_workspace_entries, root)}

    @app.post("/api/sessions/{sid}/workspace/open")
    async def session_workspace_open(sid: str):
        """Open the chat's workspace in the OS file manager. Localhost app on
        the user's own machine; scoped to the session's recorded workspace —
        never an arbitrary path from the request."""
        s = sessions.load(sid)
        if s is None:
            return JSONResponse({"error": "no such session"}, status_code=404)
        ws = str(s.get("workspace") or "").strip()
        import pathlib as _pl
        if not ws or not _pl.Path(ws).is_dir():
            return JSONResponse({"error": "no workspace folder"},
                                status_code=404)
        try:
            if platform.system() == "Windows":
                os.startfile(ws)                       # noqa: S606
            elif platform.system() == "Darwin":
                subprocess.Popen(["open", ws])
            else:
                subprocess.Popen(["xdg-open", ws])
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)
        return {"opened": ws}

    @app.post("/api/sessions/{sid}/workspace/pick")
    async def session_workspace_pick(sid: str, body: dict | None = None):
        """Show the OS folder picker and RETURN the chosen path.

        Deliberately does not persist: `POST /api/sessions/{sid}` stays the one
        write path, with the optimistic-retry save (`_patch_session`) that keeps
        a mid-turn arming from being clobbered. `body.initial` is only where the
        dialog opens — never what gets stored.

        204 means the owner closed the dialog, which is a normal outcome; 503
        means no dialog could be shown at all, with the reason, because those two
        must not look alike to the UI.
        """
        s = sessions.load(sid)
        if s is None:
            return JSONResponse({"error": "no such session"}, status_code=404)
        initial = str((body or {}).get("initial") or "").strip() \
            or str(s.get("workspace") or "").strip()
        # Off the loop: the dialog blocks until a human answers, and this loop
        # serves every live stream (see the single-worker note above).
        picked = await asyncio.to_thread(folder_picker.pick_folder, initial)
        if picked.path:
            return {"path": picked.path}
        if picked.cancelled:
            return Response(status_code=204)
        return JSONResponse({"error": picked.reason}, status_code=503)

    @app.get("/api/sessions/{sid}")
    async def get_session(sid: str):
        s = sessions.load(sid)
        if s is None:
            return JSONResponse({"error": "no such session"}, status_code=404)
        # D3a: the single-session body carries the same flag as the rail rows.
        return {**s, "streaming": sid in _streaming}

    @app.get("/api/sessions/{sid}/export")
    async def export_session(sid: str, fmt: str = "md"):
        s = sessions.load(sid)
        if s is None:
            return JSONResponse({"error": "no such session"}, status_code=404)
        from urllib.parse import quote
        raw = str(s.get("title") or "chat")
        stem = "".join(ch for ch in raw if ch.isascii()
                       and (ch.isalnum() or ch in " -_")).strip() or "chat"
        ext = ".md" if fmt == "md" else ".json"
        disp = (f'attachment; filename="{stem}{ext}"; '
                f"filename*=UTF-8''{quote(raw)}{ext}")
        if fmt == "md":
            return Response(sessions.export_markdown(s), media_type="text/markdown",
                            headers={"Content-Disposition": disp})
        if fmt == "json":
            return JSONResponse(s, headers={"Content-Disposition": disp})
        return JSONResponse({"error": f"unknown format: {fmt}"}, status_code=400)

    @app.post("/api/sessions/{sid}/duplicate")
    async def duplicate_session(sid: str):
        d = sessions.duplicate(sid)
        if d is None:
            return JSONResponse({"error": "no such session"}, status_code=404)
        return d

    @app.post("/api/sessions/{sid}")
    async def update_session(sid: str, body: dict | None = None):
        body = dict(body or {})
        # AUDIT 01-3: type-check BEFORE validate_params, which calls `.items()`
        # on `params` and 500s on a list. `validate_field_types` also coerces
        # null to the field's empty value.
        try:
            sessions.validate_field_types(body)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        if "params" in body:
            try:
                body["params"] = sessions.validate_params(body["params"])
            except ValueError as e:
                return JSONResponse({"error": str(e)}, status_code=400)
        if "effort" in body and body["effort"] not in sessions.EFFORT_LEVELS:
            return JSONResponse(
                {"error": "effort: must be one of "
                 + "/".join(x or "blank" for x in sessions.EFFORT_LEVELS)},
                status_code=400)
        if "permission" in body and \
                body["permission"] not in sessions.PERMISSION_MODES:
            return JSONResponse(
                {"error": "permission: must be one of "
                 + "/".join(sessions.PERMISSION_MODES)},
                status_code=400)
        # R6-ACP-TURN: refuse the VALUE for the same reason `permission` is checked.
        # The adapter asks `== "acp"`, so an unknown name would silently mean `exec` —
        # a chat that appears to have been switched to the transport that can answer a
        # permission prompt and was not. A silent fallback to the OTHER wire is the
        # failure this check exists to prevent.
        if "mcode_transport" in body and \
                body["mcode_transport"] not in sessions.MCODE_TRANSPORTS:
            return JSONResponse(
                {"error": "mcode_transport: must be one of "
                 + "/".join(sessions.MCODE_TRANSPORTS)},
                status_code=400)
        if "harness" in body:
            # Refuse the VALUE, not the turn. The seam's contract is that a
            # session never silently gets a backend other than the one it asked
            # for, so a name that cannot run is a bad write here — rather than a
            # session that 400s on every turn afterwards with no way back that
            # the UI can offer. `resolve` also canonicalises the name, so "DSH"
            # is stored as "dsh" and the picker's value always matches.
            try:
                body["harness"] = _harness.resolve(
                    body["harness"], port=upstream_port).name
            except _harness.HarnessError as e:
                return JSONResponse({"error": str(e)}, status_code=400)
        s = await asyncio.to_thread(_patch_session, sid, body)
        if s is None:
            return JSONResponse({"error": "no such session"}, status_code=404)
        return s

    async def _compact(s: dict, keep: int):
        """Summarize all but the last `keep` messages into `s["digest"]`, move
        them to `s["archive"]` (never destroyed), save. Returns (session,
        archived_count), or None if there was nothing to compact. Raises on a
        summarizer failure. Shared by the manual endpoint and auto-compact."""
        msgs = list(s.get("messages", []))
        snapshot_n = len(msgs)
        old = msgs[:-keep] if keep else list(msgs)
        recent = msgs[-keep:] if keep else []
        if not old:
            return None
        activity["last"] = _now()   # AUDIT F14: a fold is the engine working
        def _render(m: dict) -> str:
            content = m.get("content", "")
            if not isinstance(content, str):   # vision parts: keep the text
                content = " ".join(
                    p.get("text", "") if p.get("type") == "text" else "[image]"
                    for p in content if isinstance(p, dict))
            return f"{m.get('role', 'user')}: {content}"

        # FOLD, don't swallow. Summarising the whole session in one request made
        # the feature impossible: the thing that reduces context had to prefill
        # all of it first, in a single call that could not finish on any session
        # big enough to need it. Each chunk is bounded, so each call completes;
        # the running digest carries meaning forward across them.
        pp, tg = measured_rates()
        chunks = compact_chunks(old)
        digest = (s.get("digest") or "").strip()
        for i, chunk in enumerate(chunks, 1):
            if not chunk:
                continue
            head = ("Previous summary:\n" + digest + "\n\n") if digest else ""
            payload = (_COMPACT_PROMPT + "\n\n" + head
                       + "\n".join(_render(m) for m in chunk))
            budget = compact_timeout(len(payload), pp, tg)
            _log.info("compact: chunk %d/%d, %d chars, allowing %.0fs",
                      i, len(chunks), len(payload), budget)
            resp = await client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": payload}],
                      "stream": False, "temperature": 0.3,
                      "id_slot": AUX_SLOT,
                      # compact_timeout is sized for a plain summary; a
                      # template left to its default thinks first
                      "chat_template_kwargs": {"enable_thinking": False}},
                timeout=budget)
            if resp.status_code != 200:
                raise RuntimeError(await _upstream_error(resp))
            got = (resp.json()["choices"][0]["message"]["content"]
                   or "").strip()
            if not got:
                raise RuntimeError("summarizer returned an empty digest")
            digest = got
        if not digest:
            raise RuntimeError("summarizer returned an empty digest")
        # Nothing above touched `s`. A failure part-way through a fold leaves the
        # session exactly as it was — the archive is the user's manuscript and a
        # half-applied compaction is worse than none.
        #
        # AUDIT F4: docs/audit-2026-09-04-full.md — and nothing above may be
        # written back from the pre-await snapshot either. A fold takes minutes
        # (one engine call per chunk, each budgeted 120-3600s) and `save` is a
        # whole-row replace, so a prompt sent and answered while it ran used to
        # be erased: not in messages, not in archive, not in the digest. Reload
        # here and keep whatever the session gained.
        fresh = sessions.load(s["id"])
        if fresh is None:
            return None          # deleted while folding: never resurrect it
        stored = list(fresh.get("messages", []))
        if len(stored) < snapshot_n:
            # the stored list no longer contains the prefix we summarised, so
            # `recent` is not the tail of anything we can reason about — a
            # second compaction landed. Ours is stale; discard it whole rather
            # than reshuffle someone else's fold.
            raise RuntimeError("this session was compacted while the fold was "
                               "running — nothing was changed, try again")
        grew = stored[snapshot_n:]
        archive = list(fresh.get("archive", [])) + old
        # AUDIT F5: docs/audit-2026-09-04-full.md — the cap now applies to RUNS
        # only, and spills what it drops first. It exists because a run compacts
        # often (small ctx budget) and re-serialises the whole session on every
        # save, which is real write amplification over a 20h run. A chat has no
        # such cadence, and its archive is the user's manuscript: the docstring
        # nine lines above says these messages are "never destroyed", and two
        # design specs say "nothing is destroyed". They now aren't.
        if fresh.get("run_id") and len(archive) > ARCHIVE_MAX:
            if _spill_archive(fresh["id"], archive[:-ARCHIVE_MAX]):
                archive = archive[-ARCHIVE_MAX:]
            # spill failed -> keep the whole archive. An unbounded row costs
            # writes; losing the only raw copy costs the work itself.
        fresh["digest"] = digest
        fresh["archive"] = archive
        fresh["messages"] = recent + grew
        sessions.save(fresh, base_rev=fresh[sessions.REV_KEY])
        s.update(fresh)          # the caller's snapshot now matches the store
        return s, len(old)

    @app.post("/api/sessions/{sid}/compact")
    async def compact_session(sid: str, body: dict | None = None):
        s = sessions.load(sid)
        if s is None:
            return JSONResponse({"error": "no such session"}, status_code=404)
        # AUDIT F4: docs/audit-2026-09-04-full.md — refuse to fold a chat that
        # is mid-reply. Both orderings destroyed work: the turn's save landing
        # last silently reverted a digest that cost minutes to compute, and the
        # fold landing last erased the reply. The v2 composer's send guard reads
        # `streaming`, so this is the same rule the client already lives by.
        if sid in _streaming:
            return JSONResponse(
                {"error": "this chat is still generating — compact it once "
                          "the reply has finished"}, status_code=409)
        try:
            keep = max(0, int((body or {}).get("keep", 6)))
        except (TypeError, ValueError):
            return JSONResponse({"error": "keep: must be an integer"},
                                status_code=400)
        try:
            result = await _compact(s, keep)
        except sessions.StaleWriteError:
            return JSONResponse(
                {"error": "this chat changed while it was being compacted — "
                          "nothing was written; try again"}, status_code=409)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=502)
        if result is None:
            return JSONResponse({"error": "nothing to compact"}, status_code=400)
        sess, archived = result
        return {"session": sess, "archived": archived}

    @app.delete("/api/sessions/{sid}")
    async def delete_session(sid: str):
        # Review 2026-11: stop whatever is still working for this chat BEFORE
        # erasing what it wrote. A turn or a run that outlived the purge kept
        # writing — prefix snapshots, undo, spills, slot 0 — for a chat that
        # no longer existed, and nothing would ever delete that again. The
        # turn's cancel lands between rounds (an external agent's adapter
        # kills its process); a run is stopped the way its Stop button does.
        ev = _cancels.get(sid)
        if ev is not None:
            ev.set()
        stored = await asyncio.to_thread(sessions.load, sid)
        rid = str((stored or {}).get("run_id") or "")
        task = _run_tasks.get(rid) if rid else None
        if rid:
            await stop_run(rid)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + DELETE_WAIT_SECS
        while ((sid in _streaming or (task is not None and not task.done()))
               and loop.time() < deadline):
            await asyncio.sleep(0.05)
        # The permanent purge (owner request 2026-11-02): file unlinks and
        # engine slot erases are blocking, so off the event loop. Anything a
        # turn still writes after the wait is dropped by its writer (the chat
        # is tombstoned first); the receipt says so if one was still running.
        receipt = await asyncio.to_thread(sessions.purge, sid)
        if receipt is not None and sid in _streaming:
            receipt["left"].append(
                "a reply was still being generated when the chat was deleted; "
                "the engine holds it until another chat uses its main slot or "
                "the model is unloaded")
        if receipt is None:
            return JSONResponse({"error": "no such session"}, status_code=404)
        # this process's beliefs about the deleted chat: its growth chain, and
        # — once slot 0 is erased — the claim that slot 0 is warm for anything
        points = _PREFIX_STATE["last_points"]
        for key in [k for k in points if k[1] == sid]:
            del points[key]
        if MAIN_SLOT in receipt["removed"].get("engine_slots", []):
            _PREFIX_STATE["warm_key"] = ""
        return receipt

    @app.get("/api/presets")
    async def list_presets():
        return presets.list_presets(registry)

    @app.get("/api/harnesses")
    async def list_harnesses(check: int = 0):
        """The agent backends, and what choosing one would cost.

        Every listed backend can be handed a turn; `installed` (is the SDK/CLI
        present?) is kept separate from `runnable` (can a turn be handed to it?),
        so a probe is never mistaken for a working integration. The two are equal
        for all three backends today, and they are separate fields because they
        answer different questions — an adapter can exist for something that is
        not installed here.

        `check=1` also asks each backend what version it actually is and reports
        whether it still matches the build its adapter was measured against.
        OFF by default because it starts a process per backend, and the menu is
        wanted immediately: the caller fetches the plain list first and this one
        after, so the warning arrives a moment late instead of the menu arriving
        a moment late.
        """
        from . import harness as _harness
        # RIGMA'S port, not the engine's. `upstream_port` is llama-server, which
        # this app proxies to; an external harness pointed there would speak to
        # the engine directly and bypass Rigma altogether — the opposite of what
        # the seam is for. Same source as `openai_base` below.
        _s = st.read_state() or {}
        _public = int(_s.get("public_port") or 0) or upstream_port + 1
        harnesses = _harness.list_harnesses()
        if check:
            # A version probe per backend, so only for a caller who asked.
            try:
                known = {c.get("name"): c for c in await asyncio.to_thread(_harness.conformance)}
            except Exception:
                known = {}
            for h in harnesses:
                c = known.get(h.get("name")) or {}
                h["version"] = str(c.get("version") or "")
                # True / False / None, and None is NOT False: it means one side
                # could not say, which is a different sentence to the owner.
                h["drift"] = c.get("drift")
        return {"built_in": _harness.NATIVE,
                "endpoint": _harness.endpoint_for(_public),
                "harnesses": harnesses}

    @app.post("/api/presets")
    async def create_preset(body: dict | None = None):
        body = body or {}
        return presets.create(name=body.get("name", "New preset"),
                              system_prompt=body.get("system_prompt", ""),
                              greeting=body.get("greeting", ""),
                              params=body.get("params"))

    @app.post("/api/presets/{pid}")
    async def update_preset(pid: str, body: dict | None = None):
        if presets.is_builtin(pid):
            return JSONResponse({"error": "builtin preset"}, status_code=403)
        p = presets.load(pid)
        if p is None:
            return JSONResponse({"error": "no such preset"}, status_code=404)
        for k in presets.MUTABLE_FIELDS:
            if k in (body or {}):
                p[k] = body[k]
        presets.save(p)
        return p

    @app.delete("/api/presets/{pid}")
    async def delete_preset(pid: str):
        if presets.is_builtin(pid):
            return JSONResponse({"error": "builtin preset"}, status_code=403)
        if not presets.delete(pid):
            return JSONResponse({"error": "no such preset"}, status_code=404)
        return {"ok": True}

    # --- global skills -------------------------------------------------
    @app.get("/api/skills")
    async def list_skills():
        return skills.list_skills()

    @app.post("/api/skills")
    async def save_skill(body: dict | None = None):
        body = body or {}
        try:
            return skills.save_skill(body.get("name", ""),
                                     body.get("content", ""))
        except skills.SkillNameError as e:
            # the name becomes a filename, so a bad one is refused, not
            # silently rewritten into some other file
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.delete("/api/skills/{name}")
    async def delete_skill(name: str):
        if not skills.delete_skill(name):
            return JSONResponse({"error": "no such skill"}, status_code=404)
        return {"ok": True}

    async def _external_turn(s: dict, backend, cancel=None):
        """One turn driven by an EXTERNAL agent backend.

        Choosing a backend means IT owns the tool surface, the system prompt and
        its own transcript — that is the trade, and the backend's `unsupported`
        list says so on the menu rather than after the fact. Rigma keeps the
        MODEL: the backend is pointed at Rigma's own /v1, so the combo, the KV
        policy and the context size that fits this machine are unchanged. And
        Rigma keeps the rendering, so the reply lands in the same rail and the
        same transcript as a native turn.

        The backend is a SUBPROCESS doing blocking IO, so it runs in a worker
        thread and hands events over a queue. A harness that stalls must not
        stall Rigma's event loop — the AUDIT F16/F36 family.

        Which adapter drives it comes from the seam's own table, so this loop
        names no backend: adding one is a new module and a table entry, and this
        function does not change.
        """
        adapter = _harness.adapter(backend.name)
        # R5-PERSIST: the agent's DURABLE state, accumulated as the backend
        # reports it. Goals, todos and plan mode outlive the turn that reported
        # them, so the panel must not empty when the turn ends — which is exactly
        # what it did, because the UI drew them from the live turn only.
        #
        # Seeded from the stored row so a backend that reports a goal once and
        # never again does not erase it on the next turn.
        #
        # SUBAGENTS ARE DELIBERATELY ABSENT. A subagent row names a child process
        # belonging to the turn that spawned it; restoring one would claim a child
        # that is long gone. `usage` is absent for a different reason: it arrives
        # every step, so persisting it would turn one turn into a write storm for
        # a number that describes a step, not the conversation.
        _agent_state: dict = dict(s.get("agent_state") or {})

        def _persist_agent_state() -> None:
            """Write the durable agent state onto the session row.

            Mid-turn and GUARDED, the way `unlocked_tools` does it at :2611:
            reload the row so this never writes a stale message list over another
            writer's, set the one field, and save against the revision just read.
            Failures are swallowed on purpose — a panel that did not persist still
            works for the rest of THIS turn, and the next event tries again.
            """
            try:
                cur = sessions.load(s["id"])
                if cur:
                    cur["agent_state"] = _agent_state
                    sessions.save(cur, base_rev=cur[sessions.REV_KEY])
            except Exception:
                pass

        if adapter is None:
            # Unreachable while `runnable` and the table agree, and reported
            # rather than silently running the native loop if they ever don't.
            yield _sse({"message": f"no adapter drives {backend.label}"},
                       event="error")
            return
        sid = s["id"]
        state = st.read_state() or {}
        prompt = _turn_prompt(s) or "Continue where you left off."
        sys_prompt = str(s.get("system_prompt") or "") or _default_prompt()
        # The backend's OWN handle on this conversation, handed in and read back
        # out. Without it every turn starts the agent from nothing and its
        # session — its plan, its subagents, its goals — is thrown away each
        # time, which is most of what makes it worth having. Keyed by backend so
        # a switch away and back resumes the right one.
        hstate: dict = {"session_id": str(
            (s.get("harness_sessions") or {}).get(backend.name) or "")}
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        END = object()

        # R3-CTX-1: an external harness cannot run a turn with no model. Its
        # adapters are handed `model=str(state.get("model") or "")`, so an empty
        # state (a UI started with no engine behind it) reaches mcode as "at least
        # one --model <id> is required" and DSH as a runner that exits 1 with an
        # empty stderr tail. Both are true and neither names the cause, which is
        # two screens away: there is no model loaded. Say so here instead.
        if not str(state.get("model") or "").strip():
            yield _sse({"message": "no model is loaded, so there is nothing for "
                                   "this harness to run against — load a model "
                                   "from the Models tab, or start one with "
                                   "`rigma up --model <slug>`"}, event="error")
            yield b"data: [DONE]\n\n"
            return

        # R6-ACP-TURN: mcode has TWO wires and this session chooses between them.
        #
        # `exec` stays the default: it is the transport that has been exercised
        # against a real engine. `acp` is offered because it is the only one of the
        # two that can ANSWER a question — on `exec`, `smart` deciding to ask blocks
        # the chat permanently, because there is no interaction host at all.
        #
        # Resolved ONCE here. The test is an explicit CAPABILITY on the adapter rather
        # than the adapter's module name: a name check would keep answering True if the
        # driver were renamed away, and then the ACP path would be reported as taken
        # while `exec` silently ran — the kind of lie that survives a review. If the
        # capability is ever missing while the field says "acp", the turn says so
        # instead of quietly running the other wire.
        _use_acp = str(s.get("mcode_transport") or "exec") == "acp"
        _acp_driver = getattr(adapter, "drive_turn_acp", None) if _use_acp else None
        if _use_acp and _acp_driver is None:
            yield _sse({"message": "this chat is set to drive mcode over ACP, but "
                                   "the adapter has no ACP driver — the turn was not "
                                   "run, because running it over `exec` instead would "
                                   "not be the transport you chose"}, event="error")
            yield b"data: [DONE]\n\n"
            return

        def _answer_permission(method: str, params: dict):
            """Ask the USER, and block this thread until they answer.

            R6-ACP-APPROVE. This runs on the ACP client's READER thread, which is
            blocked for as long as it waits — so the wait is bounded, and on expiry the
            request is DECLINED rather than left unanswered. mcode waits forever on
            silence, so a timeout that returned nothing would wedge the transport
            instead of the turn.

            Returns None when nobody answers, which `drive_turn_acp` reports as
            `cancelled` — the protocol's own word for "no answer", deliberately not the
            same as a denial. A timeout is not a decision the user made.
            """
            tool_call = params.get("toolCall") or {}
            request_id = str(tool_call.get("toolCallId") or "")
            slot = {"requestId": request_id, "allow": None, "kind": "permission",
                    "event": threading.Event()}
            _approvals[sid] = slot
            # The UI is told through the SAME `approval/asked` channel DSH uses, so
            # the governance trail already has somewhere to draw it. The `requestId`
            # is what the answer has to quote back.
            loop.call_soon_threadsafe(q.put_nowait, _harness.TurnEvent(
                "state", event="approval/asked", data={
                    "id": request_id,
                    "toolName": str(tool_call.get("title") or ""),
                    "reason": "mcode is asking; this turn is waiting for your answer",
                    "awaiting": True,
                }))
            try:
                answered = slot["event"].wait(_APPROVAL_WAIT_SECS)
            finally:
                # Cleared even on the timeout path: a slot left behind would let a
                # later click answer a question that no longer exists.
                _approvals.pop(sid, None)
            if not answered:
                return None
            return slot["allow"]

        def _answer_question(method: str, params: dict):
            """Ask the USER a question, and block this thread until they answer.

            B4. mcode's `ask_user` arrives as an ACP `elicitation/create` request.
            `_pump` passed `on_permission` only, so `drive_turn_acp` answered every
            elicitation with `decline` and the agent silently took its
            non-interactive fallback — nobody was ever shown the question.

            This is the SAME handshake as `_answer_permission`: the same
            `approval/asked` event, the same `/api/sessions/{sid}/approval`
            route. A second mechanism would be a second thing to keep in step,
            and the UI already reads this channel.

            OD12-n2: the slot lives in `_questions`, keyed by the REQUEST ID
            minted here, not in the per-session `_approvals`. A question has no
            natural id (unlike a permission's toolCallId), so one slot per
            session meant a second concurrent question for the same session
            overwrote the first — and, worse, the first handler's `finally`
            popped the second's slot, leaving a live question unanswerable.

            Returns the answer object, or None when nobody answered — which
            `drive_turn_acp` reports as `answer_elicitation(accepted=False)`, a
            REAL decline mcode can fall back from, not a request left waiting.

            OD-12: whichever way this ends, the DECISION is published on the same
            `approval/decided` channel the ask went out on. It used to be published
            nowhere, so an expired question left the row `awaiting` with a live form
            whose next click hit the route's 409 — the server knew it had declined
            and said nothing.
            """
            # ACP carries no id for an elicitation (unlike a permission's
            # toolCallId), so one is minted here: the route refuses an answer whose
            # id does not match the pending request, and a stale card must not
            # decide a later question.
            request_id = "q-" + os.urandom(4).hex()
            # OD12N2-n1: the slot names the session whose turn asked, so the route
            # can refuse an answer that arrives on ANOTHER chat's route — the
            # scoping the pre-OD12-n2 per-session `_approvals` slot had for free.
            slot = {"requestId": request_id, "answer": None, "kind": "question",
                    "event": threading.Event(), "lock": threading.Lock(),
                    "expired": False, "sid": sid}
            # OD12N2-n2: registered INSIDE the guarded region. The ask is published
            # between registration and the wait, and a raising publish (a closed
            # loop at shutdown) used to leave the slot behind — new for a dict that
            # is never overwritten, unlike the per-session `_approvals`.
            try:
                # OD12-n2: keyed by request id, so each question has its own slot
                # and the route finds it by the id it was asked with.
                _questions[request_id] = slot
                # Same `approval/asked` channel as a permission ask. `kind` is what
                # lets the UI draw a question form rather than an allow/deny card;
                # the message and the requested schema are the question.
                loop.call_soon_threadsafe(q.put_nowait, _harness.TurnEvent(
                    "state", event="approval/asked", data={
                        "id": request_id,
                        "kind": "question",
                        "question": str(params.get("message") or ""),
                        "schema": params.get("requestedSchema") or {},
                        "reason": "mcode is asking a question; this turn is waiting "
                                  "for your answer",
                        "awaiting": True,
                    }))
                answered = slot["event"].wait(QUESTION_WAIT_SECS)
                if not answered:
                    # OD-12. The timeout is re-checked under the slot's lock, which
                    # the answer route also holds while it sets the event, so "the
                    # wait gave up" and "the user answered" cannot both be true.
                    # Without the lock a click in the instant after `wait()`
                    # returned False would be accepted by the route (200) while this
                    # handler had already declined — the server contradicting itself
                    # about the same request.
                    with slot["lock"]:
                        answered = slot["event"].is_set()
                        if not answered:
                            slot["expired"] = True
            finally:
                # Cleared even on the timeout path, exactly like a permission slot —
                # but only THIS question's slot, so a first question finishing can
                # never pop a second one that is still waiting (OD12-n2).
                _questions.pop(request_id, None)
            # The decision, in the shape `approval/decided` already has: the SAME id
            # as the ask, plus a verdict. `decision` is the field that names the
            # outcome; `outcome` carries the same value because that is the field the
            # governance fold already reads, and a second vocabulary would be a
            # second thing to keep in step. A just-in-time answer wins: it sets the
            # event under the lock before the expiry can be claimed, so `answered`
            # is True here and no `expired` is ever emitted for it.
            decision = "answered" if answered else "expired"
            loop.call_soon_threadsafe(q.put_nowait, _harness.TurnEvent(
                "state", event="approval/decided", data={
                    "id": request_id,
                    "kind": "question",
                    "decision": decision,
                    "outcome": decision,
                }))
            if not answered:
                return None
            return slot["answer"]

        def _pump() -> None:
            """Drain the adapter on a worker thread. It never raises: a driver
            failure comes back as an error event, so the turn still ends."""
            try:
                if _use_acp:
                    _events = _acp_driver(
                        prompt,
                        base_url=_harness.endpoint_for(
                            _public_port(upstream_port)),
                        model=str(state.get("model") or ""),
                        system_prompt=sys_prompt,
                        session_id=sid, cwd=str(s.get("workspace") or ""),
                        max_tokens=EXTERNAL_MAX_TOKENS,
                        context_window=int(state.get("ctx") or 0) or 32768,
                        state=hstate, cancel=cancel,
                        permission=str(s.get("permission") or "full"),
                        on_permission=_answer_permission,
                        on_question=_answer_question)
                else:
                    _events = adapter.drive_turn(
                        base_url=_harness.endpoint_for(
                            _public_port(upstream_port)),
                        model=str(state.get("model") or ""),
                        prompt=prompt, system_prompt=sys_prompt,
                        session_id=sid, cwd=str(s.get("workspace") or ""),
                        max_tokens=EXTERNAL_MAX_TOKENS,
                        context_window=int(state.get("ctx") or 0) or 32768,
                        state=hstate, cancel=cancel,
                        permission=str(s.get("permission") or "full"))
                for ev in _events:
                    loop.call_soon_threadsafe(q.put_nowait, ev)
            except Exception as e:              # pragma: no cover - defensive
                loop.call_soon_threadsafe(
                    q.put_nowait, _harness.TurnEvent("error", str(e)))
            finally:
                loop.call_soon_threadsafe(q.put_nowait, END)

        # The badge in the transcript names WHICH backend this is; this line
        # says what that costs, so the two are not the same sentence twice.
        yield _sse({"note": "An external agent is driving this turn: it uses "
                            "its own tools and system prompt, so Rigma's "
                            "tool-call repair does not apply to it."},
                   event="notice")
        task = asyncio.create_task(asyncio.to_thread(_pump))
        said: list = []
        thought: list = []
        trace: list = []
        try:
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    # The adapter is what honours `cancel` — killing mcode's child is
                    # the adapter's job. This is the backstop for one that does not:
                    # a stop that leaves the stream open forever is worse than no
                    # stop button, because the reader cannot tell the difference
                    # between "stopping" and "broken". A cancelled `get` loses no
                    # item; the queue wakes the next waiter instead.
                    if cancel is not None and cancel.is_set():
                        yield _sse({"note": "stopped"}, event="notice")
                        break
                    continue
                if ev is END:
                    break
                if ev.kind == "text":
                    said.append(ev.text)
                    yield _sse({"delta": ev.text})
                elif ev.kind == "thinking":
                    thought.append(ev.text)
                    yield _sse({"delta": ev.text}, event="think")
                elif ev.kind == "tool":
                    # The backend's own call id when it has one. Falling back to
                    # the tool NAME collapses two calls to the same tool in one
                    # turn onto a single chip, because the frontend matches a
                    # result to the first still-running chip with that id.
                    _tid = str((ev.data or {}).get("id") or "") or ev.name
                    yield _sse({"id": _tid, "name": ev.name,
                                "args": ev.args or {}}, event="tool")
                elif ev.kind == "tool_result":
                    _tid = str((ev.data or {}).get("id") or "") or ev.name
                    # `ok` goes on the wire. The trace below has always
                    # recorded it and the live chip never received it, so the
                    # UI guessed the outcome from the result text. `None`
                    # means the backend did not say, which the chip draws as
                    # unknown rather than as a tick.
                    yield _sse({"id": _tid, "name": ev.name,
                                "result": ev.text, "ok": ev.ok},
                               event="tool_result")
                    trace.append({"name": ev.name, "result": ev.text, "ok": ev.ok,
                                  "ts": _now()})
                elif ev.kind == "state":
                    # A STRUCTURED fact from the backend: a goal, a todo list, a
                    # plan-mode switch, a subagent's lifecycle, a token count.
                    # Each gets its own SSE name so the UI can render it as the
                    # thing it is. These capabilities only exist at all because
                    # the capability patch mounts them; see
                    # harness_dsh.capability_patch().
                    _ev = ev.event or ""
                    _data = ev.data or {}
                    if _ev == "goal/change" or _ev == "goal":
                        # R4-MCODE-1: `goal` is mcode's name for the same fact.
                        # The adapter has emitted it since it was written
                        # (harness_mcode.py:711, from the `details` of a
                        # goal_create/get/update result) and NOTHING rendered it:
                        # this chain matched DSH's slash names only, so every
                        # mcode goal fell through to the drop below. The payload
                        # is passed through whole either way — `chat/goal.ts`
                        # normalises mcode's own field names, deliberately, so
                        # reshaping it here would mean guessing at a schema this
                        # side does not own.
                        # R5-PERSIST: the payload is stored WHOLE and unreshaped,
                        # exactly as it goes on the wire — `chat/goal.ts` owns the
                        # two backends' field names, so normalising here would mean
                        # this side guessing at a schema it does not own, and the
                        # stored copy would then drift from the live one.
                        #
                        # EXCEPT the clear tombstone. `{operation: "clear",
                        # cleared: true}` carries no `goal` key, and the frontend
                        # reads it as "blank the panel" (chat/goal.ts
                        # `isGoalCleared`, added in R4-GOAL-1). Storing the
                        # tombstone as-is would mean a RELOAD resurrects the goal
                        # that was just cleared, because the durable panel would
                        # normalise the tombstone and find no objective. So a clear
                        # stores nothing, which is what the panel showed.
                        _cleared = (
                            str(_data.get("operation") or "").lower() == "clear"
                            or _data.get("cleared") is True
                        )
                        _agent_state["goal"] = None if _cleared else _data
                        _persist_agent_state()
                        yield _sse(_data, event="goal")
                    elif _ev == "todo/write" or _ev == "todos":
                        # R4-MCODE-1: same again — mcode's name for the todo list.
                        _todos = _data.get("todos")
                        _todos = _todos if isinstance(_todos, list) else []
                        # R5-PERSIST: the store already renders this as a whole-list
                        # assignment (`todo_write` REPLACES, never merges), so the
                        # durable copy is the same shape the wire carries.
                        _agent_state["todos"] = _todos
                        _persist_agent_state()
                        yield _sse({"todos": _todos}, event="todos")
                    elif _ev.startswith("tool-workflow/"):
                        # R6-WORKFLOW: one SSE name for the four lifecycle events,
                        # with the DSH name carried alongside so the store can tell a
                        # run from an agent and a start from an end. Same shape as the
                        # `approval/` arm below, and for the same reason: the four are
                        # one fact evolving, so four SSE names would mean four arms
                        # that must be kept in step.
                        #
                        # The run is also ACCUMULATED here, and written only when it
                        # ends. A reload has no turn to fold four events into, so the
                        # durable copy has to be the FOLDED run — and folding means
                        # keeping the agents, which arrive one `agent-start` at a time.
                        # Persisting only what `run-end` carries would store a run with
                        # no agents in it, which is the panel's whole content.
                        #
                        # The write happens on `run-end` and nowhere else: mid-flight
                        # writes would be one per agent, and a run restored from a
                        # reload could never finish, because the turn that would have
                        # ended it is gone.
                        #
                        # Keyed by `runId` because the four events are one run
                        # evolving; a row per event would show a run four times.
                        _rid = str(_data.get("runId") or "")
                        _runs = list(_agent_state.get("workflow") or [])
                        _run = next((r for r in _runs
                                     if str(r.get("runId") or "") == _rid), None)
                        if _run is None:
                            # An unseen id OPENS a run. `agent-start` can arrive with no
                            # `run-start` — the runner only began forwarding these in
                            # R6-WORKFLOW, and a resumed session carries a run's later
                            # events without its first. Refusing it would drop real
                            # activity to avoid drawing a header.
                            _run = {"runId": _rid, "name": "", "stopReason": "",
                                    "done": False, "agents": []}
                            _runs.append(_run)
                        if _ev == "tool-workflow/run-start":
                            _run["name"] = str(_data.get("name") or "")
                        elif _ev == "tool-workflow/agent-start":
                            _seq = _data.get("seq")
                            _run["agents"].append({
                                "seq": _seq if isinstance(_seq, int) else -1,
                                "label": str(_data.get("label") or ""),
                                "childId": str(_data.get("childId") or ""),
                                "phase": str(_data.get("phase") or ""),
                                "outcome": "",
                            })
                        elif _ev == "tool-workflow/agent-end":
                            _seq = _data.get("seq")
                            _hit = next((a for a in _run["agents"]
                                         if a.get("seq") == _seq), None)
                            if _hit is None:
                                # An outcome with no start is still a fact; dropping
                                # it would make a run look shorter than it was.
                                _run["agents"].append({
                                    "seq": _seq if isinstance(_seq, int) else -1,
                                    "label": "", "childId": "", "phase": "",
                                    "outcome": str(_data.get("outcome") or ""),
                                })
                            else:
                                _hit["outcome"] = str(_data.get("outcome") or "")
                        elif _ev == "tool-workflow/run-end":
                            _run["done"] = True
                            _run["stopReason"] = str(_data.get("stopReason") or "")
                        # Kept in memory either way so the next event of this run
                        # continues it; CAPPED because a long PTC session runs many
                        # times and the durable copy is a record, not a log.
                        _agent_state["workflow"] = _runs[-20:]
                        if _ev == "tool-workflow/run-end":
                            _persist_agent_state()
                        yield _sse({"event": _ev, "data": _data},
                                   event="workflow")
                    elif _ev == "plan/mode":
                        _active = bool(_data.get("active"))
                        _agent_state["plan_mode"] = _active
                        _persist_agent_state()
                        yield _sse({"active": _active},
                                   event="plan_mode")
                    # R6-ACP: mcode's control plane, which the `exec` transport
                    # cannot report at all. These arrive only over the Agent Client
                    # Protocol. Each is passed through whole and unreshaped: the
                    # shapes are mcode's own (`mcode/session/queue_update` and
                    # friends) and `chatStore.ts` owns them, so normalising here
                    # would mean this side guessing at a schema it does not own.
                    #
                    # The `goal` case above already covers `mcode/session/goal_update`,
                    # because the adapter emits it as `event="goal"` — the same fact
                    # DSH reports, so it reuses the panel that already exists rather
                    # than growing a second one.
                    elif _ev == "acp_queue":
                        yield _sse(_data, event="acp_queue")
                    elif _ev == "acp_delegation":
                        yield _sse(_data, event="acp_delegation")
                    elif _ev == "acp_config":
                        yield _sse(_data, event="acp_config")
                    elif _ev == "acp_commands":
                        yield _sse(_data, event="acp_commands")
                    elif _ev == "acp_plan":
                        yield _sse(_data, event="acp_plan")
                    elif _ev == "acp_current_session":
                        # Nothing to draw: it says which session mcode considers
                        # current, which is only meaningful to mcode itself. Dropped
                        # HERE rather than left to the frontend's default arm, so it
                        # cannot be mistaken later for an unhandled event.
                        pass
                    elif _ev.startswith("subagent"):
                        # R4-MCODE-1: mcode's payload is FLAT (taskId,
                        # subSessionId, name, status) while DSH's is a lifecycle
                        # pair carrying `childSessionId`. Both are passed as
                        # `{event, data}` and the UI's fold reduces them; see
                        # chat/subagents.ts, which is where the two shapes meet.
                        yield _sse({"event": _ev, "data": _data}, event="subagent")
                    elif _ev == "usage":
                        yield _sse(_data, event="usage")
                    elif _ev.startswith("approval/"):
                        # One SSE name for the three approval events, with the
                        # DSH name carried alongside so the UI can tell an ASK
                        # from a DECISION from a POLICY SWITCH. `asked` and
                        # `decided` share an `id`; the UI pairs them.
                        #
                        # R6-ACP: mcode's ACP permission decisions arrive on this
                        # same arm, because `drive_turn_acp` translates them into
                        # this vocabulary rather than growing a second one. That is
                        # why answering a permission prompt needed no new UI: the
                        # governance trail already draws a question and its answer.
                        yield _sse({"event": _ev, "data": _data},
                                   event="approval")
                    elif _ev == "sandbox/mode":
                        yield _sse({"mode": str(_data.get("mode") or ""),
                                    "source": str(_data.get("source") or "")},
                                   event="sandbox")
                    elif _ev == "permission/preset":
                        yield _sse({"preset": str(_data.get("preset") or "")},
                                   event="permission_preset")
                    elif _ev == "session/title":
                        # The SERVER's title, which is authoritative — Rigma's own
                        # auto-title is a guess made without it. Sent separately
                        # from `meta` so the rail can adopt it without waiting for
                        # a turn to end.
                        _title = str(_data.get("title") or "").strip()
                        if _title:
                            yield _sse({"title": _title}, event="session_title")
                    elif _ev.startswith("llm/retry"):
                        # A scheduled retry, or the moment its wait ended. Passed
                        # through whole: `failure` is an object and `maxRetries` is
                        # ABSENT for an unbounded policy, and the UI needs to be
                        # able to tell "attempt 3 of 5" from "attempt 3, no limit".
                        yield _sse({"event": _ev, "data": _data},
                                   event="llm_retry")
                    elif _ev.startswith("compaction/"):
                        # The DSH compaction lifecycle, which the native path
                        # already reports through `masked`/`housekeeping`/
                        # `compacted`. One SSE name, with the DSH name carried
                        # alongside so the UI can fold the four into one bracket.
                        #
                        # The payload is passed through WHOLE rather than
                        # reshaped here: `summary` is a ContentBlock list and
                        # `shadowedSeqs` is a list, and flattening either in the
                        # server would mean the fold in the UI could no longer
                        # count what it was given.
                        yield _sse({"event": _ev, "data": _data},
                                   event="compaction")
                    # An event name from a NEWER DSH than this Rigma knows is
                    # dropped rather than guessed at, the same way an unknown
                    # TurnEvent kind is: a wrong rendering is worse than none.
                elif ev.kind == "notice":
                    yield _sse({"note": ev.text}, event="notice")
                elif ev.kind == "error":
                    yield _sse({"message": ev.text}, event="error")
            try:
                await task                          # the pump is done; reap it
            except Exception:
                pass                                # it reports its own failures
        finally:
            # AUDIT 02-4: a client disconnect (tab refresh, sleeping laptop)
            # throws GeneratorExit / CancelledError into this generator at its
            # current `yield`, which used to unwind straight past the `await
            # task` above and the save below. Nothing set `cancel`, so the
            # harness subprocess — and every subagent it owns — kept running and
            # billing against Rigma's /v1 while its events piled into a queue
            # with no consumer. This is the external path's half of the AUDIT F7
            # teardown the native loop already has. Every call here is
            # synchronous on purpose: a `finally` executing under GeneratorExit
            # must not await (the same constraint as `_abandon_tasks`).
            if cancel is not None:
                try:
                    cancel.set()
                except Exception:
                    pass
            _abandon_tasks([task])
            try:
                _save_external_reply(
                    sid, "".join(said), trace, "".join(thought), backend.name,
                    backend_session=str(hstate.get("session_id") or ""))
            except Exception:
                _log.exception("could not persist an external turn's partial "
                               "reply")
        yield b"data: [DONE]\n\n"

    async def _llm_turn(s: dict, cont: bool = False, cancel=None):
        # THE HARNESS SEAM. A session can name an external agent backend; when
        # it does, that backend owns the turn. `resolve` REFUSES rather than
        # falling back, so a session that asked for DSH and quietly got the
        # native loop cannot happen — the chat route already turned a refusal
        # into a 400 before reaching here. This second call covers the paths
        # that reach the loop WITHOUT that route: a run and a macro.
        try:
            _backend = _harness.resolve(s.get("harness"), port=upstream_port)
        except _harness.HarnessError as e:
            yield _sse({"message": str(e)}, event="error")
            return
        # Which backend drove this turn, told to the client UP FRONT — an
        # external turn can take a minute before its first token, and a badge
        # that only appears with the reply is a badge the reader waits for. It
        # is sent for every turn, native included: a marker that is only
        # sometimes present is one the reader has to interpret.
        #
        # Its OWN event name, not `meta`. `meta` already means three things
        # (ctx/timings at the end of a turn, and a new title from the titler),
        # and it is suppressed on a failed turn precisely because a turn that
        # produced nothing must not report a context size. Backend identity is
        # true whether or not the turn succeeded, so it cannot share that name.
        yield _sse({"name": _backend.name, "label": _backend.label},
                   event="harness")
        if _backend.name != _harness.NATIVE:
            async for chunk in _external_turn(s, _backend, cancel):
                yield chunk
            return
        preset = presets.resolve(s.get("preset_id", ""), registry) \
            if s.get("preset_id") else None
        # Where a turn's wall clock actually goes. The owner reported ~2 minutes
        # of "Generating" before the first thinking token, on turns whose
        # prefill the engine log shows finishing in under 4 seconds — at 32K and
        # 64K alike, so neither prefill nor context explains it. The gap is
        # somewhere between here and the first streamed delta. Measure it
        # instead of reasoning about it (2026-08-28).
        _turn_t0 = time.perf_counter()
        _marks: list = []
        # AUDIT F14: docs/audit-2026-09-04-full.md — the idle auto-unload clock
        # was stamped only by the chat route and the /v1 proxy. A run and a
        # macro reach the engine through _llm_turn on the internal client and
        # bypassed both, so the keepalive poller saw an idle server and killed
        # the engine underneath a running job. Stamp where the work is.
        activity["last"] = _now()
        # how many messages the store held when this turn took its snapshot;
        # everything after it is this turn's own (AUDIT F4/F7)
        _snapshot_n = len(s.get("messages", []))

        def _mark(label: str) -> None:
            _marks.append((label, time.perf_counter() - _turn_t0))

        msgs = sessions.build_messages(s, _default_prompt(), preset)
        _mark("build_messages")
        # Warm the slot from the deepest snapshot this conversation starts
        # with. Reopening a long chat, switching between chats and branching
        # all arrive here with a cold slot that would otherwise re-prefill the
        # whole history — four minutes at 120K on this machine.
        # AUDIT F13: docs/audit-2026-09-04-full.md — threaded. kvcache.slot_action
        # uses SYNCHRONOUS httpx with timeout=120, so reading a multi-gigabyte KV
        # snapshot off disk stopped the single-worker event loop outright: every
        # other tab's tokens, the status poll and a run's heartbeat all froze for
        # the duration. The unload path already wraps the same call this way.
        await asyncio.to_thread(_prefix_warm, msgs, str(s.get("id") or ""))
        _mark("prefix_warm")
        # R3-CHAT-3: compact BEFORE the request, not only after a successful one.
        #
        # Auto-compaction fires at the END of a turn, using the engine's real
        # `prompt_tokens`. That works while the chat grows normally, but it cannot
        # rescue a chat that is ALREADY over the window: the turn that would have
        # triggered the compaction never completes, so `prompt_tokens` is never
        # reported, so the compaction never runs. The chat 400s on every message
        # from then on and the only way out is manual — which is exactly the state
        # a user cannot diagnose.
        #
        # NOT for a run. A run has its own answer to this — masking observations,
        # which shrinks the environment's replies and leaves the model's own
        # reasoning byte-identical — and the end-of-turn path already prefers it
        # for exactly that reason: summarising is lossy in the worst direction for
        # an agent, which navigates by exact strings (filenames, error text, the
        # argument that worked). Summarising a run here would silently replace the
        # better mechanism with the worse one and, measurably, lengthen
        # trajectories. A run's durable state is on disk, so a wedged run is a
        # restart rather than a lost conversation.
        #
        # The estimate is deliberately crude (chars / 2, where the measured range
        # on this machine is roughly 1-4 chars per token) and is only used to
        # decide whether to compact EARLY. A false positive costs one summary; a
        # false negative leaves the wedged chat wedged, so the constant is chosen
        # on the pessimistic side of the measured range.
        if (s.get("auto_compact", True) and not s.get("run_id")
                and len(s.get("messages", [])) > AUTO_COMPACT_KEEP):
            _wctx = compact_budget(s, (st.read_state() or {}).get("ctx", 0))
            if _wctx:
                _est = context.session_chars(msgs) // 2
                if _est >= AUTO_COMPACT_FRACTION * _wctx:
                    try:
                        _done = await _compact(s, AUTO_COMPACT_KEEP)
                        if _done is not None:
                            s = _done[0]
                            msgs = sessions.build_messages(
                                s, _default_prompt(), preset)
                            yield _sse({"note": "compacted before sending — the "
                                                "chat was over this model's "
                                                "context window"},
                                       event="notice")
                    except Exception:
                        # Never fatal: a summariser that is down must not stop the
                        # user sending a message. The turn proceeds and reports
                        # whatever the engine says, as before.
                        _log.exception("pre-send compaction failed")
        # nudges are consumed by the turn that just read them: a reminder
        # that re-injects every turn is nagging, not a trigger. Whether this
        # turn WAS started by a queued nudge is carried to _fire_triggers
        # (AUDIT 03-1): guard #1 — a trigger never fires on its own action —
        # reads that fact, and with the flag hardcoded False it was dead code.
        s["_turn_was_triggered"] = bool(s.get("pending_nudges"))
        s["pending_nudges"] = []
        # steer the reply's opening: llama-server continues from a trailing
        # assistant message AND echoes that prefix back in its output, so we
        # must NOT also add it ourselves. Prefill doesn't combine with tools.
        use_tools = bool(s.get("use_tools")) and not cont
        prefill = "" if (cont or use_tools) else (s.get("prefill") or "")
        if not prefill.strip():
            prefill = ""
        if prefill:
            msgs = msgs + [{"role": "assistant", "content": prefill}]
        params = sessions.effective_params(s, preset, _model_defaults())
        effort = s.get("effort", "")
        specs, tctx, trace = None, None, []
        # The tool surface is only chosen inside `if use_tools:` below. These
        # defaults exist so the round loop's unlock check can be unconditional
        # — with tools off there is nothing to widen and nothing to refresh.
        _surface = "all"
        _advertised: list = []
        # what the delegate helper ran inside its firewall (AUDIT F32)
        delegate_log: list = []
        if use_tools:
            from pathlib import Path as _Path

            from . import rag
            from . import tools as toolkit
            has_vision = _engine_has_vision(registry)
            run_id = s.get("run_id", "")
            run_profile = s.get("run_profile", "all")
            # a method-creation chat is offered the builder tools and NOTHING
            # else, so the model there cannot wander into the real toolset
            builder_only = bool(s.get("method_draft_id"))
            tctx = {"allow_code": bool(s.get("allow_code")),
                    # AUDIT 13-3: execution needs its own explicit confirmation;
                    # the destructive-command regex is only an advisory. The
                    # session setting is the way back to the old behaviour.
                    "confirm_exec": bool(s.get("confirm_exec")),
                    # AUDIT 13-2: reads are workspace-confined and outbound
                    # POSTs carrying a body are refused unless the session
                    # grants them; both are explicit opt-ins.
                    "allow_absolute_reads": bool(s.get("allow_absolute_reads")),
                    "allow_outbound_post": bool(s.get("allow_outbound_post")),
                    # R3-TOOL-4: and writing outside the workspace. A grant the
                    # ctx omits is not "unset" to the tool, it is false — so a
                    # field missing here would make the UI control a no-op.
                    "allow_absolute_writes": bool(
                        s.get("allow_absolute_writes")),
                    # OD-2: the absolute write roots that need no blanket
                    # grant. A ctx that omitted it would make every allowlisted
                    # destination fail, so it is named here like the grants.
                    "write_allowlist": list(s.get("write_allowlist") or []),
                    "workspace": s.get("workspace") or str(_Path.home()),
                    # which chat the tools are working for, so what they leave
                    # on disk (undo snapshots, spilled results, MCP artifacts)
                    # can be erased with it (owner request 2026-11-02)
                    "session_id": str(s.get("id") or ""),
                    "has_vision": has_vision,
                    "run_id": run_id, "profile": run_profile,
                    "method_draft_id": s.get("method_draft_id", ""),
                    # this loop IS the host for the sentinel tools (delegate,
                    # use_tools) — without it run_tool refuses them, which is
                    # what stops a method macro from receiving raw control
                    # bytes (AUDIT F37)
                    "can_host_loop_tools": True,
                    # what read_file has already sent this turn, so a model
                    # that fires two spellings of one filename in parallel is
                    # not charged twice for the same content (2026-08-21)
                    "_reads": {},
                    # UIUX-22: grounded sources, collected by the RAG tool and
                    # read back after each round so the UI can show WHICH of the
                    # user's files an answer came from. On the context, not the
                    # transcript: it is display state, so it must not reach the
                    # model or survive the turn.
                    "_citations": []}
            # HOW MUCH of the permitted set goes on the wire.
            #
            # A Run advertised all 32 tools = 16,490 chars (~4,100 tok), 14.6%
            # of a 32K window before the mission or one message of history
            # (measured 2026-09-20). "focused" advertises the core tier and
            # offers `use_tools` for the rest, which the session keeps for the
            # remainder of the run. Plain chat is already lean (9 tools, ~880
            # tok) and is left on "all" — the waste was only ever the Run.
            _surface = _tool_surface(run_id)
            _has_rag = rag.live_sidecar_port() is not None
            tctx["unlocked"] = [str(n) for n in (s.get("unlocked_tools") or [])]

            def _specs_now():
                return toolkit.tool_specs(
                    allow_code=tctx["allow_code"], has_rag=_has_rag,
                    workspace=tctx["workspace"], has_vision=has_vision,
                    has_run=bool(run_id), profile=run_profile,
                    builder_only=builder_only, surface=_surface,
                    unlocked=tctx["unlocked"])

            specs = _specs_now()
            _advertised = list(tctx["unlocked"])
            _sem = asyncio.Semaphore(8)   # cap concurrent tool subprocesses / IO
            # Every delegate shares the one aux slot, so more than two only
            # queue there (owner request 2026-11-18, after a round of 10). Its
            # own gate: a delegate waiting on the engine must not hold an IO
            # permit that a plain read_file needs.
            _delegate_sem = asyncio.Semaphore(2)

            # read-only exploration set for the delegate helper. No writes, no
            # code, and no delegate — a helper that delegates recurses forever.
            _DELEGATE_TOOLS = {"read_file", "find_files", "grep",
                               "list_directory", "sample_files",
                               "current_datetime"}

            async def _delegate_call(question: str, path: str) -> str:
                """The context firewall. A FRESH message list — the main
                session's history never crosses this boundary — does the messy
                multi-step exploration and only the condensed answer returns.
                The single biggest context-engineering win per the research:
                a 2000-file listing lives and dies inside this helper."""
                # `surface="all"` is EXPLICIT and load-bearing: the helper's
                # roster is fixed here, not filtered by the tier table, and
                # `current_datetime` is a specialist tool a focused surface
                # holds back. Relying on the default made the roster depend on
                # a signature change somewhere else — point this at "focused"
                # and the helper silently loses a tool it is documented to have.
                sub_specs = [s for s in toolkit.tool_specs(
                    workspace=tctx["workspace"], has_run=False,
                    profile=run_profile, surface="all")
                    if s["function"]["name"] in _DELEGATE_TOOLS]
                # AUDIT F32: a narrowed ctx, not the outer session's. No code
                # execution, and no run_id — the run-scoped tools reach the
                # live run through it (methods_api.py:135 uses this pattern).
                #
                # MEASURED 2026-10-05: this also forced `allow_absolute_reads`
                # off, so `delegate` — the tool advertised for exploring files
                # and folders the chat has not read yet — could not read outside
                # the workspace in a chat whose owner had explicitly granted
                # exactly that. The READ grant now rides along, because the
                # checkbox is the owner's word and it means the same thing in
                # both loops; writes, code, outbound POSTs and run_id still do
                # not, which is what F32 narrowed.
                _sub_ctx = {**tctx, "allow_code": False, "run_id": "",
                            "confirm_exec": False,
                            "allow_absolute_reads": bool(
                                tctx.get("allow_absolute_reads")),
                            "allow_outbound_post": False,
                            "allow_absolute_writes": False,
                            # OD-2: the delegate is a narrowed ctx — it keeps
                            # NONE of the session's write roots, exactly like
                            # the grants above.
                            "write_allowlist": [],
                            "method_draft_id": "", "_reads": {}}
                q = question + (f"\n(Focus on: {path})" if path else "")
                msgs = [{"role": "system", "content":
                         "You are a research helper. Use the tools to answer "
                         "the ONE question below, then reply with a short "
                         "factual answer (under 150 words). No preamble."},
                        {"role": "user", "content": q}]
                # The inner loop runs the SAME weak model that needed every
                # guardrail in the outer loop, so it inherits the load-bearing
                # ones: temp 0.3 (syntax stability), the rescue parser, a
                # repeated-identical-call breaker, and a hard context budget.
                # An unguarded 5-hop inner loop was review-flagged as a
                # context-collapse vector, and runs 1-2 proved the model earns
                # the concern.
                seen_calls: set = set()
                for _hop in range(5):
                    if sum(len(str(m.get("content", ""))) for m in msgs) > 24_000:
                        break               # context budget: answer with less
                    resp = await client.post(
                        "/v1/chat/completions",
                        json={"messages": msgs, "stream": False,
                              "tools": sub_specs, "temperature": 0.3,
                              "max_tokens": 1200, "id_slot": AUX_SLOT,
                              # a template left to its default thinks at full
                              # effort and spends all 1200 tokens before it
                              # calls a tool (measured 2026-11-18)
                              "chat_template_kwargs": {
                                  "enable_thinking": False}},
                        timeout=240.0)
                    if resp.status_code != 200:
                        return "delegate failed: " + await _upstream_error(resp)
                    m = resp.json()["choices"][0]["message"]
                    calls = m.get("tool_calls") or []
                    if not calls:
                        ans = (m.get("content") or "").strip()
                        r_name, r_args = toolkit.rescue_tool_call(ans)
                        if r_name and r_name in _DELEGATE_TOOLS:
                            calls = [{"id": f"rescued-{_hop}", "type":
                                      "function", "function": {
                                          "name": r_name,
                                          "arguments": json.dumps(r_args)}}]
                        else:
                            return _clip(ans, 900) if ans else \
                                "delegate returned no answer"
                    msgs.append({"role": "assistant",
                                 "content": m.get("content") or "",
                                 "tool_calls": calls})
                    for tc in calls[:2]:
                        fn = tc.get("function") or {}
                        cargs, _n = toolkit.repair_json_args(
                            fn.get("arguments", ""))
                        sig = (fn.get("name", ""),
                               json.dumps(cargs or {}, sort_keys=True))
                        if sig in seen_calls:
                            msgs.append({"role": "tool",
                                         "tool_call_id": tc.get("id", ""),
                                         "content": "you already made exactly "
                                         "this call — answer the question now "
                                         "with what you have"})
                            continue
                        seen_calls.add(sig)
                        # AUDIT F32: docs/audit-2026-09-04-full.md — the
                        # allowlist is enforced HERE too. It gated what the
                        # helper is advertised and the rescue-parser path, but
                        # the normal tool_calls path handed fn["name"] straight
                        # to cached_run, and run_tool resolves aliases against
                        # the full registry (bash -> run_shell), so a tool the
                        # helper was never offered still executed — inside what
                        # the comment above calls a read-only firewall, with
                        # tctx carrying run_id, so ask_user (which pauses the
                        # run) and manage_plan (which rewrites plan steps) were
                        # reachable from it. Resolve the alias first, then test
                        # membership.
                        want = toolkit.resolve_tool_name(
                            str(fn.get("name", ""))) or fn.get("name", "")
                        if want not in _DELEGATE_TOOLS:
                            delegate_log.append({"name": want, "ok": False,
                                                 "blocked": True,
                                                 "ts": _now()})
                            msgs.append({
                                "role": "tool",
                                "tool_call_id": tc.get("id", ""),
                                "content": f"'{want}' is not available to a "
                                "research helper — you may only use: "
                                + ", ".join(sorted(_DELEGATE_TOOLS))})
                            continue
                        result = await asyncio.to_thread(
                            toolkit.cached_run, want, cargs or {}, _sub_ctx)
                        # the helper's calls are otherwise absent from the
                        # transcript, the run log and the post-mortem: only the
                        # condensed answer comes back. Recorded on the assistant
                        # message (UI-only — build_messages strips it) rather
                        # than in `trace`, which feeds context, run scoring and
                        # the turn signature; the whole point of the firewall is
                        # that this exploration does NOT re-enter context.
                        delegate_log.append(
                            {"name": want, "args": cargs or {},
                             "ok": not str(result).startswith("error"),
                             "ts": _now()})
                        msgs.append({"role": "tool",
                                     "tool_call_id": tc.get("id", ""),
                                     "content": _clip(str(result), 4000)})
                return "delegate hit its round limit without a final answer"

            def _unlock_tools(cargs) -> str:
                """`use_tools`: widen THIS session's advertised set.

                The tier table keeps a Run's tool list short; this is the way
                back to everything it held down. A name is honoured only when
                permission already allowed it — `lockable_names` is derived
                from the same filters `tool_specs` uses — so asking for
                run_shell in a session with no code access is refused, not
                granted. A tier is not a permission, and neither is this.
                """
                allowed = toolkit.lockable_names(
                    allow_code=tctx["allow_code"], has_rag=_has_rag,
                    workspace=tctx["workspace"], has_vision=has_vision,
                    has_run=bool(run_id), profile=run_profile,
                    builder_only=builder_only)
                cargs = cargs or {}
                want = cargs.get("names") or []
                if isinstance(want, str):
                    want = [want]
                want = [str(n).strip() for n in want if str(n).strip()]
                hidden = allowed - {x["function"]["name"] for x in specs}
                if not want or str(cargs.get("help", "")).lower() == "list":
                    if not hidden:
                        return ("Every tool you can use is already in your "
                                "list. There is nothing held back.")
                    rows = []
                    for n, desc in toolkit.describe_tools(sorted(hidden)):
                        rows.append("- " + n + ": " + _clip(desc, 100))
                    return ("Held back (call use_tools(names=[...]) for any of "
                            "these):\n" + "\n".join(rows))
                got, refused, already = [], [], []
                for n in want:
                    if n not in allowed:
                        refused.append(n)      # permission, not a tier, says no
                    elif n in hidden:
                        got.append(n)          # held back by its tier: unlock it
                    else:
                        already.append(n)      # on the wire already
                for n in got:
                    if n not in tctx["unlocked"]:
                        tctx["unlocked"].append(n)
                out = ""
                if got:
                    # Mid-turn, guarded: reload the row so this never writes a
                    # stale message list over another turn's, then add the one
                    # field. Same shape the run loop uses for run_profile.
                    try:
                        cur = sessions.load(s["id"])
                        if cur:
                            cur["unlocked_tools"] = sorted(
                                set(tctx["unlocked"]))
                            sessions.save(cur,
                                          base_rev=cur[sessions.REV_KEY])
                    except Exception:
                        pass          # an unlock that failed to persist still
                                      # works for the rest of THIS turn, and the
                                      # end-of-turn merge unions tctx into the
                                      # row, so it is never lost either
                    out = ("Unlocked for the rest of this session: "
                           + ", ".join(got) + ". They are in your tool list "
                           "from your NEXT step — call one then.")
                if already:
                    out += ("\nAlready in your tool list: "
                            + ", ".join(already) + ".")
                if refused:
                    out += ("\nNot available in this session (permission): "
                            + ", ".join(refused) + ".")
                return out.strip() or "Nothing to unlock."

            async def _run_call_inner(name, cargs):
                """Run one tool (cached, capped) and resolve any image sentinel
                into base64 vision payloads. Returns (result_text, imgs|None)."""
                if name == "delegate":
                    async with _delegate_sem:
                        return await _delegate_call(
                            str((cargs or {}).get("question", "")),
                            str((cargs or {}).get("path", ""))), None
                if name == "use_tools":
                    return _unlock_tools(cargs), None
                async with _sem:
                    result = await asyncio.to_thread(toolkit.cached_run,
                                                     name, cargs, tctx)
                result = _spill_big_result(name, result, tctx)
                imgs = None
                if result.startswith(toolkit.IMAGE_SENTINEL):
                    payload = result[len(toolkit.IMAGE_SENTINEL):]
                    payload, _, note = payload.partition("\x00")
                    ipaths = [p for p in payload.split("\n") if p]
                    try:
                        imgs = await asyncio.gather(*[
                            asyncio.to_thread(toolkit.encode_image_data_uri, p)
                            for p in ipaths])
                        names = ", ".join(_Path(p).name for p in ipaths)
                        result = f"loaded {len(imgs)} image(s): {names}{note}"
                    except Exception as e:
                        result, imgs = f"error loading image: {e}", None
                return result, imgs

            async def _run_call(name, cargs):
                """`_run_call_inner`, timed and reported on the console.

                Every tool call is the moment a turn either advances or stalls,
                and until now the ONLY place it appeared was the chat UI — whose
                thinking block collapses when a round produces text, so a turn
                that was running its fourth tool looked exactly like a turn that
                had finished. The terminal is the view that cannot be collapsed
                or scrolled away, so it gets one line per call: what ran, how
                long it took, how much it returned. Never the result itself —
                that is already in the transcript, and a result can be a 64 KB
                file dump.
                """
                began = time.monotonic()
                _log.info("tool -> %s%s", name, _brief_args(cargs))
                try:
                    result, imgs = await _run_call_inner(name, cargs)
                except BaseException as e:
                    # A cancelled call is not a failed one, but both end the
                    # line — and a `finally` here would report "ok" for a
                    # CancelledError, which is the lie this line exists to avoid.
                    # The type, not the message: an exception's text can quote
                    # the arguments (REVIEW-2026-11 serve-security-1).
                    _log.warning("tool <- %s %.1fs %s", name,
                                 time.monotonic() - began, type(e).__name__)
                    raise
                ok = not str(result).startswith("error")
                _log.info("tool <- %s %.1fs %s %d chars%s", name,
                          time.monotonic() - began, "ok" if ok else "FAILED",
                          len(result or ""),
                          f" +{len(imgs)} image(s)" if imgs else "")
                return result, imgs
        text, thinking, failed, resp = "", "", False, None
        usage, timings = {}, {}
        # AUDIT F7: docs/audit-2026-09-04-full.md — CHECKPOINTING. Nothing
        # generated during a turn used to be persisted until it completed: the
        # text, the reasoning and the whole tool trace lived in these locals
        # until the block far below, which is plain code after the streaming
        # loop, not a `finally`. Cancelling the SSE generator (a tab refresh, a
        # sleeping laptop, a server restart) throws CancelledError /
        # GeneratorExit, neither of which is an Exception subclass, so even the
        # broad `except` around the stream never saw them — eight minutes and
        # 3500 words went with the socket. Every CHECKPOINT_SECS the accumulated
        # work is written into the session as ONE assistant message flagged
        # `partial`, replaced in place on the next checkpoint and replaced again
        # by the finished message at the end. `live` is what the USER has seen:
        # deltas from every round, never reset, so the stored partial matches
        # the screen.
        _ckpt = {"id": f"ck{time.time_ns()}", "at": time.monotonic(),
                 "live": "", "saved": False, "final": False, "unsaved": False}

        def _partial_message() -> dict:
            m = {"role": "assistant",
                 "content": _strip_think(_with_prefill(prefill, _ckpt["live"])),
                 "partial": True, "ckpt_id": _ckpt["id"],
                 # UI-only, like every other notice: both transcripts already
                 # render this field, so a recovered reply says what it is
                 # without either frontend changing.
                 #
                 # DR3: a turn whose FINISHED reply could not be saved is not an
                 # interrupted reply — every word is there, and telling the user
                 # to "say continue" invites them to append to a complete
                 # answer. The two cases get different words.
                 "notice": (
                     "_(this reply could not be saved as a finished turn — the "
                     "session kept changing underneath it. The text above is "
                     "what was generated; copy anything you need.)_"
                     if _ckpt["unsaved"] else
                     "_(this reply was interrupted — the text above is what had "
                     "been generated. Say **continue** to resume it.)_")}
            if thinking:
                m["thinking"] = thinking
            if trace:
                m["tool_trace"] = list(trace)
            return m

        def _without_checkpoint(msgs: list) -> list:
            """This turn's partial only — another turn's must survive."""
            return [m for m in msgs if m.get("ckpt_id") != _ckpt["id"]]

        def _write_checkpoint() -> None:
            """Replace this turn's partial in the STORE.

            Synchronous on purpose: load and save are one unbroken stretch, so
            nothing can land between them, and a cancellation in flight cannot
            interrupt a write that never awaits."""
            entry = _partial_message()
            if not (entry["content"].strip() or entry.get("thinking")
                    or entry.get("tool_trace")):
                return              # nothing generated yet; don't write a stub
            fresh = sessions.load(s["id"])
            if fresh is None:
                return              # deleted mid-turn: there is nothing to hold
            kept = _without_checkpoint(list(fresh.get("messages", [])))
            # The v2 Stop button captures the on-screen partial and PUTs it
            # back (chatStore.ts alreadySaved); if that write lands first, a
            # checkpoint on top of it would show the reply twice. Same rule,
            # same 64-char prefix test, from this side.
            head = entry["content"].strip()[:64]
            tail_m = kept[-1] if kept else None
            if (head and tail_m and tail_m.get("role") == "assistant"
                    and head in str(tail_m.get("content") or "")):
                return
            fresh["messages"] = kept + [entry]
            try:
                sessions.save(fresh, base_rev=fresh[sessions.REV_KEY])
            except sessions.StaleWriteError:
                return              # someone else wrote; the next tick retries
            _ckpt["saved"] = True

        def _checkpoint_due(force: bool) -> bool:
            if _ckpt["final"]:
                return False        # the finished message is already stored
            now = time.monotonic()
            if not force and now - _ckpt["at"] < CHECKPOINT_SECS:
                return False
            _ckpt["at"] = now
            activity["last"] = _now()      # AUDIT F14: this turn is alive
            return True

        def _checkpoint(force: bool = False) -> None:
            """Synchronous checkpoint, for the end-of-turn and GeneratorExit
            paths where awaiting is unsafe. The streaming path uses the
            threaded twin below."""
            if not _checkpoint_due(force):
                return
            try:
                _write_checkpoint()
            except Exception:
                # a checkpoint is insurance, never the turn's problem
                _log.exception("turn checkpoint failed")

        async def _checkpoint_threaded(force: bool = False) -> None:
            """14-5: `_write_checkpoint` is a whole-session load + save (~100 ms
            on an image-bearing chat) and it used to run on the event loop. The
            load/save pair stays unbroken inside the worker, which is what the
            sync docstring asks for."""
            if not _checkpoint_due(force):
                return
            try:
                await asyncio.to_thread(_write_checkpoint)
            except Exception:
                _log.exception("turn checkpoint failed")

        def _clear_checkpoint() -> None:
            """Take the partial back out — the turn ended with nothing worth
            keeping, so an empty bubble would be the only trace of it."""
            if not _ckpt["saved"]:
                return
            try:
                fresh = sessions.load(s["id"])
                if fresh is None:
                    return
                fresh["messages"] = _without_checkpoint(
                    list(fresh.get("messages", [])))
                sessions.save(fresh, base_rev=fresh[sessions.REV_KEY])
                _ckpt["saved"] = False
            except Exception:
                _log.exception("clearing the turn checkpoint failed")
        # agentic loop: stream a round; if the model called tools, run them,
        # feed results back and stream again; otherwise this round is the answer
        # per-turn tool-call ceiling: a safety backstop against runaway loops,
        # NOT a feature limit — session-configurable (default 25), clamped sane
        # ONE ACTION PER TURN for autonomous runs: every action returns to the
        # outer loop so it can be scored, logged, steered and interrupted. The
        # inner multi-round loop left the model unsupervised for entire hours
        # (owner saw `iter 1` after a full run; 50 tool calls in one turn).
        one_action = bool(s.get("one_action"))
        force_last = False       # one-action: allow a final look-at-images round
        max_rounds = _round_cap(s) if use_tools else 1
        hit_ceiling = False      # distinguishes "ran out of rounds" from
        hit_repeat = False       # R3-CHAT-2: stopped because the model looped
        # bound before the loop so the cancellation handler below can always
        # reach the eager tool tasks, even if a round dies before it starts any
        started: dict = {}
        # "the model chose to stop" — the limit notice used to fire on BOTH,
        # claiming a ceiling after 3 calls of a 1000-round budget (owner
        # report 2026-07-21: 'HUH?')
        # AUDIT F7: docs/audit-2026-09-04-full.md — everything a turn
        # produces is now reachable on CANCELLATION. CancelledError and
        # GeneratorExit are BaseException subclasses, so the broad `except`
        # inside the streaming loop never saw a tab refresh, a sleeping
        # laptop or a server restart; the persist block below is plain code
        # after the loop, not a `finally`, so none of it ran either. The last
        # checkpoint is forced here and the partial stays in the session,
        # flagged, instead of the reply ceasing to exist.
        try:
            # UIUX-22: how many grounded sources have already been sent to the UI
            # this turn, so each round emits only what it added.
            _cites_sent = 0
            # R3-CHAT-2: a breaker for a model that repeats itself.
            #
            # `max_rounds` defaults to 1000 and there was nothing watching for a
            # loop, so a model that kept issuing the SAME call with the SAME
            # arguments ran until the ceiling — a thousand round trips, each one
            # re-prefilling the whole transcript, which on a local card is minutes
            # of GPU time and a context full of identical tool results. The chat
            # looks busy the entire time, which is why this is worth stopping
            # rather than reporting after the fact.
            #
            # The signature is the set of (name, args) pairs in the round, so two
            # DIFFERENT calls alternating count as one repeating signature — that
            # is the same defect wearing a hat. `_repeat` resets on any round that
            # differs, so a genuinely progressing turn is untouched no matter how
            # long it is.
            _last_sig = None
            _repeat = 0
            # rounds in a row that ended with no reply and no call after tools
            # ran — a thinking model can reason for thousands of tokens and stop
            # there (owner report 2026-10-03, step 20 of a 1000-round budget).
            _quiet = 0
            for _round in range(max_rounds):
                # WHERE A NATIVE TURN STOPS. An external backend's stop kills its
                # process and lands immediately; here the only safe boundary is
                # between rounds, because a request already in flight has
                # half-written tool-call fragments in it, and abandoning those
                # mid-parse is how a repair layer invents a call nobody made.
                # So a native stop lands before the NEXT round, not mid-sentence
                # — coarser than the arm's, and said out loud rather than
                # discovered.
                if cancel is not None and cancel.is_set():
                    yield _sse({"note": "stopped"}, event="notice")
                    break
                if _round:
                    # A turn that is on its fourth round and thinking hard emits
                    # nothing for minutes: no text, no tool call, no UI movement.
                    # One line per round is the heartbeat that tells a person at
                    # the terminal the server is working rather than wedged.
                    _log.info("round %d/%d - %d tool call(s), %d chars so far",
                              _round + 1, max_rounds, len(trace), len(text))
                if _surface != "all" and tctx["unlocked"] != _advertised:
                    # A tool unlocked during THIS turn must be advertised from
                    # the next round on: under tool_choice:"required" the GBNF
                    # grammar only admits advertised names, so a tool the model
                    # cannot see is a tool it cannot call. Unlocks are saved on
                    # the session, so this normally fires once per unlock.
                    specs = _specs_now()
                    _advertised = list(tctx["unlocked"])
                # `last` MUST stay False in one-action mode: tool calls are only
                # executed when `not last` (see the tool block below), so treating
                # round 0 as last would DROP the action instead of running it.
                last = ((_round == max_rounds - 1) and not one_action) or force_last
                turn_msgs = msgs
                if use_tools and last:
                    # final round: KEEP tools advertised so a stray tool call is
                    # parsed as a call (and quietly dropped below) instead of
                    # LEAKING as raw "<tool_call>…" text into the chat — then nudge
                    # the model to answer. Withholding tools here was what leaked
                    # the raw call (owner-reported 2026-07-18).
                    # role MUST be user, not system: strict templates (this Qwen3
                    # build, line 84) raise on ANY system message that isn't the
                    # first, and llama-server turns that into HTTP 400 "Unable to
                    # generate parser for this template" — which killed real runs.
                    turn_msgs = msgs + [{"role": "user", "content": (
                        # force_last means "we just loaded images, take a look" —
                        # NOT a limit. Telling the model it hit a tool-call limit
                        # there made it reason about a constraint that isn't real.
                        "Look at the image(s) above and describe what you actually "
                        "see. Do not call another tool this turn."
                        if force_last else
                        "You have reached the tool-call limit. Do not call any more "
                        "tools — give your final answer now using what you already "
                        "gathered.")}]
                elif _quiet:
                    # transient like the nudge above: never appended to `msgs`,
                    # so it is neither persisted nor seen by later turns
                    turn_msgs = msgs + [{"role": "user", "content": (
                        "Your tool results are above. Reply now — give your "
                        "answer, or call the next tool if the task needs more.")}]
                body = {"messages": turn_msgs, "stream": True,
                        "stream_options": {"include_usage": True},
                        "id_slot": MAIN_SLOT}
                body.update(params)
                if specs:
                    body["tools"] = specs
                # GRAMMAR-FORCED tool calls on autonomous action turns: llama.cpp
                # builds a lazy GBNF grammar from the tool schemas, and
                # tool_choice:"required" makes a syntactically valid call
                # physically inevitable — deleting the "narrated the call instead
                # of making it" failure class the loop otherwise fights with
                # prose nudges and the rescue parser. Never on the final round
                # (that one wants an answer), and never for models that 400'd on
                # it (fallback below).
                engine_state = st.read_state() or {}
                engine_model = engine_state.get("model", "")
                force_call = bool(
                    one_action and specs and not last and not force_last
                    and engine_model not in _TOOL_CHOICE_UNSUPPORTED)
                if force_call:
                    body["tool_choice"] = "required"
                    if body.get("temperature") == RUN_PARAMS["temperature"]:
                        # 0.3 existed to keep tool-call SYNTAX stable — grammar
                        # now guarantees syntax at any temperature, and 0.3 is
                        # below Qwen's floor for any thinking mode (it starves
                        # reasoning and CREATES the repetition DRY then fights)
                        body["temperature"] = 0.6
                ctk = {}
                if effort == "off":
                    ctk["enable_thinking"] = False
                elif effort in sessions.QWEN_EFFORTS:
                    # a named level implies thinking is ON; the template turns the
                    # level into its own steering text, so nothing is injected here
                    ctk["enable_thinking"] = True
                    level = _effort_for_template(
                        effort, await _template_efforts(client, engine_state))
                    if level:
                        ctk["reasoning_effort"] = level
                elif effort == "on":
                    ctk["enable_thinking"] = True
                if one_action and effort != "off":
                    # Qwen3.6 agent guidance: keep prior turns' reasoning visible
                    # (reduces re-deriving the plan every turn). Templates that
                    # don't know the kwarg simply ignore it.
                    ctk["preserve_thinking"] = True
                if ctk:
                    body["chat_template_kwargs"] = ctk
                _shape_log({
                    "ev": "req", "sid": s["id"], "round": _round,
                    "msgs": [{"r": m_.get("role"),
                              "n": len(str(m_.get("content") or "")),
                              **({"calls": len(m_["tool_calls"])}
                                 if m_.get("tool_calls") else {})}
                             for m_ in turn_msgs],
                    "params": {k: v for k, v in body.items()
                               if k not in ("messages", "tools")},
                    "n_tools": len(specs or []), "ctk": ctk})
                rtext, calls, started = "", {}, {}   # started: idx -> (task, cargs)
                finish_reason = None
                try:
                    _mark("request_built")

                    async def _send_once():
                        """One attempt at the engine, and a response to stream.

                        A transient failure is raised (not swallowed) so the retry
                        wrapper can see it; a non-200 that means "this request is
                        wrong" is raised as a PERMANENT one so it is reported at
                        once instead of being retried into a delay.

                        The response is closed here on every failure path. The
                        wrapper runs this more than once, so a leaked half-open
                        streaming response per attempt would hold a socket and,
                        on llama-server, a SLOT — which is the scarce resource.
                        """
                        r = await client.send(
                            client.build_request("POST", "/v1/chat/completions",
                                                 json=body), stream=True)
                        if r.status_code == 200:
                            return r
                        try:
                            detail = await _upstream_error(r)
                        except Exception:
                            detail = f"HTTP {r.status_code}"
                        await r.aclose()
                        if r.status_code >= 500 or r.status_code in (408, 429):
                            raise httpx.HTTPStatusError(
                                detail, request=r.request, response=r)
                        raise RuntimeError(detail)

                    resp = await _res.retry_async(
                        _send_once, policy=_res.TURN, breaker=engine_breaker,
                        what="the engine request",
                        on_retry=lambda n, d, e: _log.info(
                            "engine request retry %d in %.1fs: %s",
                            n, d, _res.describe(e)))
                    if resp.status_code == 400 and "tool_choice" in body:
                        # template/engine rejects forced calls — remember, degrade
                        # to the parse-and-rescue path, and don't try again for
                        # this model
                        try:
                            await resp.aclose()
                        except Exception:
                            pass
                        _TOOL_CHOICE_UNSUPPORTED.add(engine_model)
                        body.pop("tool_choice", None)
                        if "temperature" in params:      # undo the grammar-era lift
                            body["temperature"] = params["temperature"]
                        resp = await client.send(
                            client.build_request(
                                "POST", "/v1/chat/completions", json=body),
                            stream=True)
                        if resp.status_code != 200:
                            raise RuntimeError(await _upstream_error(resp))
                    _mark("engine_responded")
                    _first_delta = True
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        payload = line[6:].strip()
                        if _first_delta and payload and payload != "[DONE]":
                            _first_delta = False
                            _mark("first_token")
                            _log.info("turn timing: %s", " ".join(
                                f"{k}={v:.2f}s" for k, v in _marks))
                        if payload == "[DONE]":
                            break
                        try:
                            obj = json.loads(payload)
                        except Exception:
                            continue
                        if "error" in obj:
                            err = obj["error"]
                            raise RuntimeError(
                                err.get("message", "upstream error")
                                if isinstance(err, dict) else str(err))
                        usage = obj.get("usage") or usage
                        timings = obj.get("timings") or timings
                        try:
                            fr = obj["choices"][0].get("finish_reason")
                            if fr:
                                finish_reason = fr
                        except Exception:
                            pass
                        try:
                            d = obj["choices"][0]["delta"]
                        except Exception:
                            d = {}
                        rdelta = d.get("reasoning_content")
                        if rdelta:
                            thinking += rdelta
                            yield _sse({"delta": rdelta}, event="think")
                            await _checkpoint_threaded()          # AUDIT F7
                        for tc in d.get("tool_calls") or []:   # accumulate by index
                            idx = tc.get("index", 0)
                            slot = calls.setdefault(idx,
                                                    {"id": "", "name": "", "args": ""})
                            if tc.get("id"):
                                slot["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["name"] = fn["name"]
                            if fn.get("arguments"):
                                slot["args"] += fn["arguments"]
                            # EAGER: the moment a call's args parse as a JSON object,
                            # start it running so its I/O overlaps the rest of
                            # generation and any sibling tool calls
                            # not in one-action mode: we keep only the FIRST call
                            # there, so eagerly starting siblings would run work we
                            # are about to drop
                            if (use_tools and not last and not one_action
                                    and idx not in started
                                    and slot["name"] and slot["args"].strip()):
                                try:
                                    _ca = json.loads(slot["args"])
                                except Exception:
                                    _ca = None
                                if isinstance(_ca, dict):
                                    yield _sse({"id": slot["id"] or f"call-{idx}",
                                                "name": slot["name"], "args": _ca},
                                               event="tool")
                                    started[idx] = (asyncio.create_task(
                                        _run_call(slot["name"], _ca)), _ca)
                        delta = d.get("content")
                        if delta:
                            rtext += delta
                            _ckpt["live"] += delta       # AUDIT F7
                            yield _sse({"delta": delta})
                            await _checkpoint_threaded()
                except Exception as e:
                    failed = True
                    msg = str(e) or "model unreachable"
                    # The retry layer wraps the real fault in `RetryExhausted`, so
                    # the specific handlers below have to look THROUGH it: the
                    # "engine is unloaded — load it again" message is only
                    # reachable if the ConnectError underneath is still visible.
                    # Without this, adding retries silently downgraded the most
                    # actionable message Rigma has into a generic "failed after 3
                    # attempts" — the state says the engine was deliberately
                    # unloaded, and the user is told to check a log.
                    cause = e.last if isinstance(e, _res.RetryExhausted) else e
                    if isinstance(cause, httpx.ConnectError):
                        msg = ("the engine is unloaded — load it again from "
                               "⚙ → Server (or run: rigma load)"
                               if (st.read_state() or {}).get("unloaded")
                               else "engine unreachable — check ⚙ → Server → log")
                        if isinstance(e, _res.RetryExhausted):
                            msg += f" (tried {e.attempts} times)"
                    elif isinstance(e, _res.RetryExhausted):
                        # The retry layer already tried, and its message names the
                        # real transport fault and how many attempts were spent.
                        # Replacing that with a generic "unreachable" would throw
                        # away the only evidence the user has.
                        msg = (f"{e}. Check ⚙ → Server → log; the engine may still "
                               f"be loading a large model.")
                    elif engine_breaker.open:
                        # A sustained outage is worth saying out loud, because it
                        # changes what the user should do: nothing will work until
                        # the engine is back, and retrying by hand will not help.
                        msg = (f"{msg} (the engine has failed "
                               f"{engine_breaker.failures} times in a row; further "
                               f"requests will be refused for "
                               f"{engine_breaker.retry_after():.0f}s)")
                    yield _sse({"message": msg}, event="error")
                finally:
                    if resp is not None:
                        await resp.aclose()
                        resp = None
                _shape_log({
                    "ev": "res", "sid": s["id"], "round": _round,
                    "failed": failed, "finish": finish_reason,
                    "prompt_n": timings.get("prompt_n"),
                    "predicted_n": timings.get("predicted_n"),
                    "tps": timings.get("predicted_per_second"),
                    "think_n": len(thinking), "text_n": len(rtext),
                    "calls": [c.get("name") for c in calls.values()]})
                if failed:
                    _abandon_tasks([t for t, _ in started.values()])
                    break
                if use_tools and not calls and not last and rtext:
                    # RESCUE: the engine's tool-call parser is nondeterministically
                    # strict — live 2026-07-20, the same request that parsed clean
                    # on replay yielded the whole call as raw text in the run, and
                    # every miss wasted a full turn until the watchdog stalled the
                    # run. If the reply contains an unmistakable call shape, parse
                    # it ourselves rather than treating the turn as prose.
                    r_name, r_args = toolkit.rescue_tool_call(rtext)
                    if r_name and r_name in {s["function"]["name"] for s in specs}:
                        yield _sse({"note": f"rescued {r_name} from raw text"},
                                   event="think")
                        calls = {0: {"id": "rescued-0", "name": r_name,
                                     "args": json.dumps(r_args)}}
                        rtext = ""          # the text WAS the call; don't keep both
                if use_tools and calls and not last:   # the model asked for tools
                    if one_action and len(calls) > 1:
                        # ONE action per turn: a model may emit several parallel
                        # tool_calls in a single round — keep the first and drop the
                        # rest, or the loop is unsupervised again at smaller scale
                        first = sorted(calls)[0]
                        calls = {first: calls[first]}
                    round_imgs = False
                    msgs.append({"role": "assistant", "content": rtext,
                                 "tool_calls": [
                                     {"id": c["id"], "type": "function",
                                      "function": {"name": c["name"],
                                                   "arguments": c["args"]}}
                                     for c in calls.values()]})
                    # collect results IN ORDER — eager tasks are already running (in
                    # parallel); calls whose args never parsed early run now
                    for idx, c in calls.items():
                        name = c["name"]
                        if idx in started:
                            task, cargs = started[idx]
                            try:
                                result, imgs = await task
                            except Exception as e:
                                result, imgs = f"error running {name}: {e}", None
                        else:
                            bad = None
                            # A generation cut by the token limit can end MID
                            # tool-call; the JSON repairer would happily balance
                            # the braces of half a write_file and execute a partial
                            # write as if it were the whole thing (silent data
                            # loss — the model believes it saved everything).
                            # Strict-parse under finish_reason=length: repaired
                            # args there mean truncation, and truncated calls are
                            # never run.
                            if finish_reason == "length":
                                try:
                                    json.loads(c["args"])
                                except Exception:
                                    yield _sse({"id": c["id"], "name": name,
                                                "args": {}}, event="tool")
                                    result, imgs = (
                                        "error: this tool call was CUT OFF by the "
                                        "token limit — its arguments were "
                                        "incomplete and it was NOT executed. Do "
                                        "NOT shorten the content. Write the SAME "
                                        "content in parts: first write_file call "
                                        "with the first part, then append=true "
                                        "calls for the rest."), None
                                    _shown = result
                                    yield _sse({"id": c["id"], "name": name,
                                                "result": _shown},
                                               event="tool_result")
                                    trace.append({"name": name, "args": {},
                                                  "result": result,
                                                  "ok": not str(result)
                                                  .startswith("error"),
                                                  "ts": _now()})
                                    msgs.append({"role": "tool",
                                                 "tool_call_id": c["id"],
                                                 "content": result})
                                    continue
                            cargs, note = toolkit.repair_json_args(c["args"])
                            if cargs is None:
                                cargs, bad = {}, ("malformed JSON arguments — "
                                                  "auto-repair failed too")
                            # note: repaired args run normally — the model is told
                            # about the repair via the result, not punished for it
                            yield _sse({"id": c["id"] or f"call-{idx}", "name": name,
                                        "args": cargs}, event="tool")
                            if bad:                 # don't run — let the model retry
                                result, imgs = (f"error: {bad} — fix the JSON and "
                                                "call again"), None
                            else:
                                result, imgs = await _run_call(name, cargs)
                        _shown = str(result)
                        if len(_shown) > 900:      # display only; the model gets it all
                            _shown = _shown[:900] + " …(display clipped — the model sees the full text)"
                        # `ok` is sent, and computed the same way the trace
                        # below computes it, so the LIVE chip and the PERSISTED
                        # one cannot disagree. Without it on the wire the chip
                        # falls back to reading the text, which happens to agree
                        # here — but only by coincidence, and the two paths would
                        # drift the moment either heuristic changed.
                        _ok = not str(result).startswith("error")
                        yield _sse({"id": c["id"] or f"call-{idx}", "name": name,
                                    "result": _shown, "ok": _ok},
                                   event="tool_result")
                        trace.append({"name": name, "args": cargs, "result": result,
                                      "ok": _ok,
                                      "ts": _now()})
                        # AUDIT F7: a completed action is exactly what must not be
                        # lost to a refresh — the file it wrote is already on disk,
                        # so a turn that forgets it happened is worse than no turn.
                        await _checkpoint_threaded(force=True)
                        msgs.append({"role": "tool", "tool_call_id": c["id"],
                                     "content": result})
                        if imgs:
                            content = [{"type": "text",
                                        "text": "(images loaded — look at them)"}]
                            for u in imgs:
                                content.append({"type": "image_url",
                                                "image_url": {"url": u}})
                            msgs.append({"role": "user", "content": content})
                            round_imgs = True
                    # UIUX-22: the grounded sources this round produced, emitted
                    # ONCE per round rather than per tool call — several
                    # `search_my_documents` calls in one round are one set of
                    # sources to the reader, and a per-call event would render the
                    # same chip list three times. `_citations` is a list on the
                    # context, so this is the tail added since the last emit.
                    _cites = tctx.get("_citations") or []
                    if len(_cites) > _cites_sent:
                        yield _sse({"sources": _cites[_cites_sent:]},
                                   event="citations")
                        _cites_sent = len(_cites)
                    if one_action:
                        if round_imgs:
                            # the images were appended for the NEXT round's request —
                            # breaking here would discard them and the model would
                            # never see a single pixel, only "image loaded" text.
                            # Take one more round (tools off) so it actually LOOKS.
                            force_last = True
                            continue
                        text = rtext               # keep any narration with the action
                        break                      # ONE action: end the turn here
                    # R3-CHAT-2: did this round ask for exactly what the previous
                    # round asked for? Compared on the RESOLVED arguments, not the
                    # raw string, so reformatting the same JSON does not read as
                    # progress. `calls` is keyed by index and holds the parsed args
                    # by the time the tool block above has run.
                    try:
                        _sig = tuple(sorted(
                            (str(c.get("name") or ""), str(c.get("args") or ""))
                            for c in calls.values()))
                    except Exception:
                        _sig = None
                    if _sig and _sig == _last_sig:
                        _repeat += 1
                    else:
                        _repeat = 0
                        _last_sig = _sig
                    if _repeat >= _REPEAT_CALL_LIMIT:
                        # A notice, never persisted as the assistant's own words —
                        # a server-authored message written into the transcript
                        # poisoned the chat once already (live corruption
                        # 2026-07-21, see the notice comment below).
                        yield _sse({"delta": (
                            f"_(Stopped: the same {len(calls)} tool call(s) with "
                            f"the same arguments were requested "
                            f"{_repeat + 1} rounds in a row without anything "
                            f"changing, so this was going to repeat until the "
                            f"round limit. The results above are real. Ask for "
                            f"something different, or point at what is wrong with "
                            f"the call.)_")})
                        hit_repeat = True
                        break
                    _quiet = 0
                    continue                       # stream the next round
                if use_tools and trace and not rtext.strip() and not last \
                        and _quiet < _QUIET_NUDGE_LIMIT:
                    # went quiet after its tools: ask for the reply instead of
                    # ending the turn on a "say continue" notice
                    _quiet += 1
                    yield _sse({"note": "no reply after the tool results — "
                                        "asking the model to answer"},
                               event="think")
                    continue
                text = rtext                       # no tool calls -> this is final
                break
            else:
                hit_ceiling = True                 # every round used, no break
            # ended mid-task with no final answer? never finish silently — but be
            # TRUTHFUL about why: running out of rounds and the model going quiet
            # after its tools are different situations with different fixes.
            # In one-action mode stopping after a single call is NORMAL, not a
            # ceiling — the notice would otherwise fire on every single action.
            # `notice`, NOT `text`: a server-authored notice persisted as the
            # ASSISTANT'S OWN WORDS poisoned the chat — the model re-read itself
            # declaring it couldn't continue and answered every later prompt
            # with instant EOS (live corruption 2026-07-21, one chat bricked).
            # The notice reaches the USER (stream + UI field) but never the model.
            notice = ""
            if (use_tools and not failed and not text.strip() and trace
                    and not one_action):
                if s.get("run_id"):
                    # in a run there is no user to say "keep going" — the loop
                    # just continues, so tell the model that instead. Runs feed
                    # driving lines, not history notices, so text stays safe here
                    notice = ("_(Reached this turn's tool-call limit. The run "
                              "continues automatically — resume the SAME step "
                              "next turn, do not start over.)_" if hit_ceiling
                              else
                              "_(You stopped without a reply. Your tool results "
                              "are above — continue the SAME step next turn.)_")
                elif hit_repeat:
                    # R3-CHAT-2: the loop notice already told the user WHY, and it
                    # is not a round-limit problem, so "raise the limit" would be
                    # the wrong advice.
                    notice = ("_(The same call was repeated until it was stopped. "
                              "The results above are real — the call itself is "
                              "what needs to change.)_")
                elif hit_ceiling:
                    notice = ("_(Reached this turn's tool-call limit while "
                              "still working — send **keep going** and I'll "
                              "continue. You can raise the limit in the chat's "
                              "settings.)_")
                else:
                    notice = ("_(The model stopped after its tool calls without "
                              "a final reply — the results are shown above. Say "
                              "**continue** if it should keep going.)_")
                yield _sse({"delta": notice})
            elif (not failed and not text.strip() and not trace
                    and not one_action):
                # THINKING-ONLY TURN. The model reasoned and then ended without an
                # answer and without calling anything. Nothing is persisted (no
                # text, no trace), so this used to vanish mid-air: the owner saw
                # "generating" for 8s and then an empty screen, with no record and
                # no reason (live report 2026-07-21). Silence is the worst possible
                # reply — say what happened. Stream-only, never persisted: an empty
                # assistant message is exactly the shape that poisons later turns.
                notice = ("_(The model spent this turn reasoning and ended without "
                          "a reply — no tools ran and nothing was saved. Say "
                          "**continue** to try again"
                          + (", or set thinking effort lower in this chat's "
                             "settings if it keeps happening" if thinking else "")
                          + ".)_")
                yield _sse({"delta": notice})
            if not failed:
                meta = {"ctx": (st.read_state() or {}).get("ctx", 0)}
                if usage.get("prompt_tokens"):
                    meta["prompt_tokens"] = usage["prompt_tokens"]
                if timings.get("predicted_per_second"):
                    meta["predicted_per_second"] = timings["predicted_per_second"]
                    telemetry["tg"] = timings["predicted_per_second"]
                if len(meta) > 1 or meta["ctx"]:
                    yield _sse(meta, event="meta")
            # persist if we have an answer OR tools already ran — a mid-loop
            # failure must not erase the record of files written / commands run
            if (text or trace) and not (cont and failed):
                if prefill:
                    s["prefill"] = ""   # consumed once, like a variant
                amend_from = None
                last = s["messages"][-1] if s["messages"] else None
                if cont and last and last.get("role") == "assistant":
                    last["content"] = last.get("content", "") + text
                    if thinking:
                        last["thinking"] = last.get("thinking", "") + thinking
                    amend_from = len(s["messages"]) - 1
                else:
                    body_text = _strip_think(_with_prefill(prefill, text))
                    if not str(body_text).strip() and trace:
                        # a tool-only action would otherwise persist an EMPTY
                        # assistant message, which some templates reject outright.
                        # Record what it actually did — useful history, and valid.
                        body_text = "→ " + ", ".join(
                            str(t.get("name", "?")) for t in trace)
                    msg = {"role": "assistant", "content": body_text}
                    if notice:
                        # UI-only field: build_messages never forwards it, so
                        # the model can't read its own refusal back as gospel
                        msg["notice"] = notice
                    if thinking:
                        msg["thinking"] = thinking
                    if trace:
                        msg["tool_trace"] = trace
                    if delegate_log:
                        # AUDIT F32: what ran behind the context firewall, so
                        # the transcript and the post-mortem can see it
                        msg["delegate_trace"] = delegate_log
                    # stats attach whenever the engine reported ANYTHING — gating
                    # on timings alone left tool-heavy turns stat-less, and the
                    # UI's context meter walked back to a stale value and froze
                    # (owner report 2026-07-21: "stuck at 8%")
                    if timings.get("predicted_per_second") or usage.get(
                            "prompt_tokens"):
                        tps = timings.get("predicted_per_second")
                        msg["stats"] = {
                            "tps": round(tps, 1) if tps else None,
                            "tokens": timings.get("predicted_n"),
                            "prompt_tokens": usage.get("prompt_tokens"),
                            "model": (st.read_state() or {}).get("model", "")}
                    s["messages"].append(msg)
                    # CARRY TOOL RESULTS ACROSS TURNS in chat, exactly as runs
                    # do. build_messages sanitises to role/content, so tool_trace
                    # never re-enters context — on the NEXT turn the model could
                    # not see what any tool returned this turn, and it edited
                    # files from MEMORY of a read made two turns ago. Live-proven
                    # 2026-07-21 on the real 35B: 3/3 perfect edits with the file
                    # in context, 0/3 without (one hallucinated edit, two forced
                    # re-reads). Newest results win the budget; the UI renders
                    # these compactly (TOOL RESULT prefix).
                    if trace and not s.get("one_action"):
                        budget, kept = 24_000, []
                        for t in reversed(trace):
                            r = _clip(str(t.get("result", "")), RESULT_MAX)
                            if kept and budget - len(r) < 0:
                                break
                            budget -= len(r)
                            kept.append((t, r))
                        kept.reverse()
                        omitted = len(trace) - len(kept)
                        body_lines = [f"TOOL RESULT {t.get('name')}: {r}"
                                      for t, r in kept]
                        if omitted:
                            body_lines.append(f"({omitted} earlier tool "
                                              "result(s) from this turn omitted)")
                        s["messages"].append({
                            "role": "user", "kind": "tool_result",
                            "tools": [{"name": t.get("name"), "ok": call_ok(t)}
                                      for t, _ in kept],
                            "content": "\n".join(body_lines)})
                # TRIGGER RULES. Evaluated after the turn, never during it: a
                # trigger that fired mid-turn would be reacting to a tool call
                # the model had not finished reasoning about. Nudges ride on the
                # session and build_messages injects them as ONE user message
                # next turn; a mute is a NOTICE, never assistant content.
                try:
                    trig_notices = _fire_triggers(s, trace, user_spoke=not cont)
                    if trig_notices and s["messages"]:
                        last_msg = s["messages"][-1]
                        if last_msg.get("role") == "assistant":
                            last_msg["notice"] = "\n".join(
                                filter(None, [last_msg.get("notice"),
                                              *trig_notices]))
                except Exception:
                    pass          # a trigger must never cost the user their turn
                # AUDIT F4/F7: docs/audit-2026-09-04-full.md — merge, never replace.
                # This save used to write OUR pre-generation snapshot of `messages`
                # back wholesale, so a compaction that finished while the reply
                # streamed was silently reverted (its digest cost minutes) and any
                # message that landed meanwhile disappeared. reload_and_extend
                # grafts this turn's messages onto whatever is stored NOW; the
                # checkpoint written during the turn is dropped in the same write,
                # because the finished message replaces it.
                my_msgs = list(s["messages"])

                def _merge_and_save() -> bool:
                    """False only when the session was deleted mid-generation."""
                    m = sessions.reload_and_extend(
                        s["id"], my_msgs, since=_snapshot_n,
                        amend_from=amend_from)
                    if m is None:
                        return False
                    out = dict(s)
                    # fields the USER can edit while a reply streams stay
                    # theirs; the rest of the session is this turn's
                    for k in _MERGE_FROM_STORE:
                        out[k] = m.get(k, s.get(k))
                    # `prefill` is the one field the turn itself owns: it is
                    # consumed exactly once (see the persist block above), so a
                    # turn that used one clears it even if the user set a new
                    # one while the reply streamed.
                    out["prefill"] = "" if prefill else m.get(
                        "prefill", s.get("prefill"))
                    out["messages"] = _without_checkpoint(m["messages"])
                    # `unlocked_tools` is written DURING the turn, by
                    # `use_tools` (see `_unlock_tools`), through its own guarded
                    # load/save. `out` is built from the PRE-turn snapshot, so
                    # leaving this field to come from there reverts every unlock
                    # the turn just made — measured on hardware 2026-09-21: the
                    # model called `use_tools` five times, was told ok=True five
                    # times, never got the tool and routed around it. Unlocks
                    # only ever accumulate, so the union of what the store holds
                    # and what this turn holds live can lose neither.
                    out["unlocked_tools"] = sorted(
                        set(m.get("unlocked_tools") or ())
                        | set((tctx or {}).get("unlocked") or ()))
                    out[sessions.REV_KEY] = m[sessions.REV_KEY]
                    sessions.save(out, base_rev=out[sessions.REV_KEY])
                    s.update(out)
                    return True

                alive, saved, last_err = True, False, None
                for _attempt in range(3):
                    try:
                        # 14-5: the whole load-merge-save runs in a worker; the
                        # pair inside stays unbroken there, and base_rev still
                        # catches a concurrent writer (hence the retry below).
                        alive = await asyncio.to_thread(_merge_and_save)
                        saved = alive
                        break
                    except sessions.StaleWriteError as exc:
                        # another writer landed between the merge and the write;
                        # merging again is the right answer
                        last_err = exc
                        _log.warning("session %s moved under the turn write; "
                                     "merging again", s.get("id"))
                    except sqlite3.OperationalError as exc:
                        # review 2026-11: the database stayed locked past the
                        # connection's wait (a long write elsewhere — the
                        # one-time scrub VACUUM, another process). The reply is
                        # still in hand; letting this escape threw it away and
                        # ran the forced checkpoint on the event loop.
                        last_err = exc
                        _log.warning("session %s: database busy (%s); trying "
                                     "the turn write again", s.get("id"), exc)
                        await asyncio.sleep(0.5)
                if not alive:
                    # the session was deleted mid-generation — discard the turn,
                    # never resurrect the chat the user just removed
                    yield b"data: [DONE]\n\n"
                    return
                if not saved:
                    # A1: all three attempts lost the CAS race, so the finished
                    # reply is NOT in the store. `alive` used to start True and
                    # was only ever assigned on SUCCESS, so exhaustion left it
                    # True and the turn was then marked final as if it had been
                    # written — the loss was silent. Say so, and leave the turn
                    # un-final so the checkpoint path can still hold the words.
                    _log.error("session %s: could not save the finished turn "
                               "after 3 attempts: %s", s.get("id"), last_err)
                    _ckpt["final"] = False
                    # DR3: the reply FINISHED; only its final store write lost.
                    # The checkpoint below is a partial, so without this it would
                    # carry the "interrupted — say continue" notice for a
                    # complete answer.
                    _ckpt["unsaved"] = True
                    yield _sse({"note": (
                        "_(This reply could not be saved as a finished turn — "
                        "the session kept changing underneath it. What you see "
                        "may not survive a reload; copy anything you need.)_")},
                        event="notice")
                    # DR3: ONE forced attempt used to be the whole fallback, and
                    # `_write_checkpoint` returns silently on `StaleWriteError`
                    # — the same contention that just beat three CAS attempts
                    # beats one more, so a short reply was stored nowhere at all.
                    # Three attempts, stopping the moment the words are on disk.
                    for _ in range(3):
                        await _checkpoint_threaded(force=True)
                        if _ckpt["saved"]:
                            break
                else:
                    _ckpt["saved"], _ckpt["final"] = False, True
                # DR3: everything below assumes `s` IS the store. When the
                # finished turn could not be saved, `s` is the pre-turn snapshot
                # plus this turn and the store has moved on — the concurrent
                # writer whose saves beat the three CAS attempts is exactly the
                # difference. Auto-compact reads `s` and WRITES from it
                # (`stored[snapshot_n:]` sliced against an in-memory length that
                # counts this turn's unsaved reply), which dropped those
                # messages; the title and prefix writes are the same shape. A
                # turn that could not be saved does no housekeeping.
                if saved:
                    # Rebuilt AFTER the save so it includes the reply that was just
                    # generated — that is what the slot actually holds now.
                    try:
                        # AUDIT F13: threaded — see the warm call at the top
                        await asyncio.to_thread(
                            _prefix_snapshot,
                            sessions.build_messages(s, _default_prompt(), preset),
                            str(s.get("id") or ""))
                    except Exception:
                        pass
                _bump_stats(timings)
                # Auto-title once the conversation has a shape (owner request
                # 2026-07-21: the rail was "Sup bro", "Hello", and three identical
                # truncations). One tiny non-streaming call after the 4th message;
                # a title the USER typed via rename is never overwritten, and
                # failure changes nothing — the truncation stays.
                try:
                    if (saved
                            and len(s.get("messages", [])) >= 4
                            and s.get("title_source") not in ("user", "auto")
                            and not s.get("run_id")):
                        convo = []
                        for m in s["messages"][:6]:
                            c = m.get("content", "")
                            if not isinstance(c, str):
                                c = " ".join(pt.get("text", "") for pt in c
                                             if isinstance(pt, dict))
                            convo.append(f"{m.get('role')}: {c[:200]}")
                        tresp = await client.post(
                            "/v1/chat/completions",
                            json={"messages": [{"role": "user", "content":
                                  "Give this conversation a title: 3 to 6 plain "
                                  "words, no quotes, no punctuation at the end. "
                                  "Reply with the title only." + chr(10)
                                  + chr(10).join(convo)}],
                                  "stream": False, "temperature": 0.3,
                                  "max_tokens": 24, "id_slot": AUX_SLOT,
                                  "chat_template_kwargs": {
                                      "enable_thinking": False}},
                            timeout=20.0)
                        if tresp.status_code == 200:
                            new_t = (tresp.json()["choices"][0]["message"]
                                     ["content"] or "").strip().strip('"')
                            new_t = new_t.splitlines()[0].strip()[:60]
                            if new_t:
                                # AUDIT F4: reload — the titling call above is an
                                # await, and writing this snapshot back would undo
                                # anything that landed during it. Only the two
                                # title fields belong to this block.
                                t_fresh = sessions.load(s["id"])
                                if t_fresh is not None:
                                    t_fresh["title"] = new_t
                                    t_fresh["title_source"] = "auto"
                                    sessions.save(
                                        t_fresh,
                                        base_rev=t_fresh[sessions.REV_KEY])
                                    s["title"], s["title_source"] = new_t, "auto"
                                    s[sessions.REV_KEY] = t_fresh[sessions.REV_KEY]
                                    yield _sse({"title": new_t}, event="meta")
                except Exception:
                    pass          # titling is never load-bearing
                # auto-compact when the window is nearly full, so the NEXT turn
                # starts small (reactive; uses the engine's real prompt_tokens).
                # DR3: skipped entirely when this turn could not be saved — the
                # fold slices the STORE with a length taken from `s`, and `s`
                # counts this turn's unsaved reply, so it dropped the concurrent
                # writer's messages. The next saved turn re-checks and folds.
                ptoks = usage.get("prompt_tokens") or 0
                wctx = compact_budget(s, (st.read_state() or {}).get("ctx", 0))
                if (saved and s.get("auto_compact", True) and ptoks and wctx
                        and ptoks >= AUTO_COMPACT_FRACTION * wctx
                        and len(s.get("messages", [])) > AUTO_COMPACT_KEEP):
                    try:
                        # Autonomous runs: mask observations FIRST. Summarising is
                        # lossy in the worst direction for an agent — it keeps the
                        # gist and drops the exact strings (filenames, error text,
                        # the argument that worked) it navigates by, which
                        # measurably lengthens trajectories. Masking shrinks only
                        # the environment's replies and leaves the model's own
                        # reasoning byte-identical. Chats keep the digest: there the
                        # prose IS the content.
                        still_over = True
                        if s.get("run_id"):
                            # chars-per-token measured from THIS session's actual
                            # content, not guessed: the engine just told us ptoks
                            # for exactly these messages, so chars/ptoks is ground
                            # truth for this trajectory's mix of prose and paths.
                            # The static constant failed in a nasty direction —
                            # path-heavy sessions tokenise near 1 char/token, so a
                            # 3× assumption let masking finish "under budget" in
                            # chars while still over in tokens, skipping the
                            # summarise fallback and setting up a context overflow
                            # on the NEXT turn. Clamped: a mid-stream ptoks can be
                            # partial or zero.
                            sess_chars = context.session_chars(s["messages"])
                            cpt = max(1.0, min(6.0, sess_chars / ptoks)) \
                                if ptoks else CHARS_PER_TOKEN
                            # ONE target for both the masking and the re-check.
                            # Masking to `budget` while judging against
                            # `fraction * budget` makes it stop just above the bar
                            # and summarise anyway — which silently defeats the
                            # whole point.
                            target = AUTO_COMPACT_FRACTION * wctx * cpt
                            masked, n = context.mask_observations(
                                s["messages"], keep_recent=AUTO_COMPACT_KEEP,
                                budget_chars=int(target))
                            if n:
                                s["messages"] = masked
                                # Reload and write ONLY `messages`. The titling
                                # call above is an await, so a whole-row write of
                                # this turn's snapshot reverts a rename or a
                                # params edit made meanwhile — AUDIT F4's shape,
                                # on the masking path. Writing the one field this
                                # block owns is what makes that impossible.
                                _mfresh = sessions.load(s["id"])
                                if _mfresh is not None:
                                    _mfresh["messages"] = masked
                                    try:
                                        sessions.save(
                                            _mfresh,
                                            base_rev=_mfresh[sessions.REV_KEY])
                                    except sessions.StaleWriteError:
                                        pass     # the next turn re-masks
                                yield _sse({"masked": n}, event="masked")
                                # Re-check on the char estimate ONLY when masking
                                # actually changed something. The engine's
                                # prompt_tokens is authoritative but describes the
                                # turn we already sent, so it cannot see the masking
                                # we just did. Chats never take this path and keep
                                # using the real token count.
                                still_over = (context.session_chars(s["messages"])
                                              >= target)
                        if still_over:
                            # AUDIT F12: docs/audit-2026-09-04-full.md — HEARTBEAT.
                            # All end-of-turn housekeeping happens after the last
                            # meta/masked chunk, so _drain_turn policed this await
                            # at IDLE_SECS (90s) rather than PREFILL_SECS. _compact
                            # folds every chunk in one un-yielding await and floors
                            # each chunk request at COMPACT_MIN_TIMEOUT (120s); at
                            # the 104 tok/s prefill this module cites for this
                            # machine a single 24,000-char chunk is 60-77s of
                            # prefill alone. So a long run reached the point where
                            # it MUST compact, was cancelled at 90s, compacted
                            # again next turn, and two freezes later died reported
                            # as "engine unresponsive" — blaming the engine for a
                            # watchdog the work could not satisfy. Ticking here
                            # makes the watchdog measure ENGINE silence again.
                            _task = asyncio.ensure_future(
                                _compact(s, AUTO_COMPACT_KEEP))
                            try:
                                while True:
                                    done, _p = await asyncio.wait(
                                        {_task}, timeout=TICK_SECS)
                                    if done:
                                        break
                                    yield _sse({"note": "compacting the context"},
                                               event="housekeeping")
                                r = _task.result()
                            finally:
                                _task.cancel()
                            if r:
                                yield _sse({"archived": r[1]}, event="compacted")
                    except Exception:
                        # AUDIT F47: docs/audit-2026-09-04-full.md — this was a bare
                        # `except: pass`. Compaction could fail permanently (a
                        # wedged aux slot, a masking signature change) while every
                        # turn still ended cleanly, and the first visible symptom
                        # was llama-server refusing a request for exceeding the
                        # context — which sent the user to the fit advisor to be
                        # told their context is too small. Non-fatal by design,
                        # NEVER invisible (memory.py:446 records the same rule).
                        _log.exception("auto-compact failed for session %s",
                                       s.get("id"))
                        _cfail = ("_(Auto-compaction failed this turn — the "
                                  "context is not shrinking. If this keeps "
                                  "happening the chat will hit the engine's "
                                  "context limit; see ⚙ → Server → log.)_")
                        yield _sse({"note": _cfail}, event="notice")
                        try:
                            # `notice` on the message is the channel both UIs
                            # already render, and it is never fed back to the
                            # model. An SSE-only warning would be invisible,
                            # which is the whole finding.
                            f2 = sessions.load(s["id"])
                            lastm = (f2 or {}).get("messages") or []
                            lastm = lastm[-1] if lastm else None
                            if lastm and lastm.get("role") == "assistant":
                                lastm["notice"] = "\n".join(filter(
                                    None, [lastm.get("notice"), _cfail]))
                                sessions.save(
                                    f2, base_rev=f2[sessions.REV_KEY])
                        except Exception:
                            _log.exception("could not attach the "
                                           "auto-compact notice")
        except BaseException:
            _checkpoint(force=True)
            # A disconnect (GeneratorExit / CancelledError) never reaches the
            # `if failed:` branch inside the loop, so the eager tool tasks of
            # the round it died in were abandoned uncancelled (AUDIT F36).
            _abandon_tasks([t for t, _ in started.values()])
            raise
        if _ckpt["saved"] and not _ckpt["final"]:
            if _ckpt["live"].strip() or trace:
                # the turn ended without reaching the persist block — an engine
                # error mid-reply, or a `continue` that failed — but the words
                # and the actions are real. Keep them, flagged, rather than
                # deleting them: deleting them IS the bug.
                _checkpoint(force=True)
            else:
                # a thinking-only turn produced no answer and ran nothing;
                # an empty bubble would be the only trace of it
                _clear_checkpoint()
        yield b"data: [DONE]\n\n"

    # AUDIT F10: docs/audit-2026-09-04-full.md — /api/server is the only handler
    # on a TIMER (5s in v2, 15s in the legacy UI) and it was the only one doing
    # its probing on the event loop. Because run_ui builds the app with
    # registry=None, expected_tg / available_backends / vram_snapshot each did a
    # full uncached Registry.load() and a probe_hardware(), whose PowerShell
    # adapter query measures 1.449s on this machine — so a streaming reply
    # stopped dead for a second and a half every fifteen seconds, and so did
    # every other request. Threaded, and memoized on the same 20s TTL and for
    # the same reason as _profile_for_fit: none of it can meaningfully change
    # between two polls. The live fields (RAM, calibration progress) are NOT
    # cached — the calibration marker is what the first-load UI watches.
    _engine_cache: dict = {"at": 0.0, "key": None, "data": None}

    def _engine_extras(s: dict) -> dict:
        key = (s.get("model"), s.get("quant"), s.get("backend"))
        if (_engine_cache["data"] is not None and _engine_cache["key"] == key
                and _now() - _engine_cache["at"] < 20):
            return dict(_engine_cache["data"])
        out: dict = {}
        out["expected_tg"] = server_ops.expected_tg(
            s["model"], s["quant"], s.get("backend", "unknown"))
        # the binary that is SERVING, which a registered engine is not the pin
        _bin = (s.get("engine_binary") or {}).get("path") or ""
        out["engine_version"] = ((server_ops.engine_identity_of(_bin) if _bin else "")
                                 or server_ops.engine_version())
        try:
            out["native_ctx"] = registry.models[s["model"]].native_ctx \
                if registry and s.get("model") in registry.models else None
        except Exception:
            out["native_ctx"] = None
        # whether this model HAS a projector at all, so the UI can offer the
        # toggle only where it means something instead of showing a dead
        # control on every text model
        try:
            out["has_mmproj"] = bool(
                registry and getattr(registry.models.get(s["model"]),
                                     "mmproj", None))
        except Exception:
            out["has_mmproj"] = False
        # Which backends this GPU can run, and which engine builds are already
        # unpacked. Without the second half the UI would offer ROCm with no hint
        # that choosing it means a ~1.2GB download first.
        try:
            out["backends"] = server_ops.available_backends(registry)
        except Exception:
            out["backends"] = []
        # R3-VLLM-4: the ENGINE RUNTIMES (llamacpp/vllm) — a different axis from
        # `backends` above, which is llama.cpp's COMPUTE backend. Kept a separate
        # key on purpose: the backend picker iterates `backends`, and putting
        # "vllm" in that list would offer it as a compute backend for llama.cpp.
        #
        # `engine` names the runtime that is RUNNING, which is not the same as the
        # list of what could. It is passed through as recorded — NOT defaulted to
        # "llamacpp" — because a default would make this route assert llama.cpp for
        # every record written before the field existed, including one from a vLLM
        # launch. The UI shows a label only when the engine was actually recorded.
        try:
            out["engine_runtimes"] = server_ops.available_engine_runtimes(registry)
        except Exception:
            out["engine_runtimes"] = []
        out["engine"] = s.get("engine") or None
        # WHICH BINARY is serving, when a launch recorded it. Separate from `engine`
        # above (the runtime): a registered third-party build can be chosen over the pin,
        # and before this the only way to find out which one was running was to read the
        # process table. `None` for a record written before the field existed, so the UI
        # shows a label only when a launch actually named its binary.
        out["engine_binary"] = s.get("engine_binary") or None
        # What the DESKTOP is holding. Windows overcommits VRAM rather than
        # refusing, so this is the difference between a plan that is resident
        # and one that is silently paged over PCIe — and it is the one number
        # the user can act on directly, by closing something.
        try:
            out["vram"] = server_ops.vram_snapshot(registry)
        except Exception:
            out["vram"] = None
        # Load-time engine decisions, on the response the Engine panel already
        # polls — so they arrive with everything else instead of only when a
        # separate call happens to succeed (AUDIT F51).
        try:
            from . import engine_log
            # A17d: the VRAM axis needs the plan's own weights+KV prediction for
            # the same ctx / cache / slots, not the log alone — without it
            # `compare_plan` reports `not_comparable` and the axis is inert.
            # DR2-1-res: `planned_vram_mb` is now DEVICE-SIDE, scaled by the
            # placement the launch recorded, so hand that placement to
            # `findings` too — it is what tells the axis the prediction is
            # already like-with-like and must not be suppressed as non-resident.
            out["engine_findings"] = engine_log.findings(
                server_ops.log_text(),
                expected_vram_mb=server_ops.planned_vram_mb(s, registry),
                expected_placement=server_ops.recorded_placement(s))
        except OSError as e:
            out["engine_findings"] = []
            out["engine_findings_error"] = f"cannot read the engine log: {e}"
        _engine_cache.update(at=_now(), key=key, data=dict(out))
        return out

    @app.get("/api/server")
    async def server_info():
        from . import server_ops
        s = st.server_running()
        if s is None:
            calib = await asyncio.to_thread(server_ops.read_calib_marker)
            if calib:   # mid-switch: old engine dead, tuning the new one
                return {"calibrating": calib, "unloaded": False}
            return JSONResponse({"error": "not running"}, status_code=404)
        info = {k: s.get(k) for k in ("model", "quant", "backend", "use_case",
                                      "ctx", "started_at", "public_port",
                                      "unloaded", "kv_cache", "no_vision")}

        def _probe() -> dict:
            out = dict(server_ops.ram_snapshot())
            out["calibrating"] = server_ops.read_calib_marker()
            out.update(_engine_extras(s))
            return out

        info.update(await asyncio.to_thread(_probe))
        info["last_tg"] = telemetry["tg"]
        info["verdict"] = server_ops.verdict(telemetry["tg"],
                                             info.get("expected_tg"))
        info["openai_base"] = f"http://127.0.0.1:{s['public_port']}/v1"
        # AUDIT F11-2: the sampling panel used to re-declare these bounds and
        # drifted from the validator that actually rejects the write. One
        # definition, sessions.PARAM_RANGES, is the one the 400 names.
        info["param_ranges"] = {k: list(v) for k, v in sessions.PARAM_RANGES.items()}
        # IMP-5: the idle auto-unload timeout is a setting, so the surface can
        # SHOW it (and say "reloading the model" after a break) instead of a
        # slow first token looking like a bug.
        from . import app_settings
        idle = app_settings.idle_unload_minutes()
        info["idle_unload_minutes"] = idle
        info["idle_unload"] = idle > 0
        return info

    @app.get("/api/settings")
    async def get_settings():
        """Server-level settings — today, the idle auto-unload timeout.

        `idle_unload_minutes` is the EFFECTIVE value (0 = never unload), which
        may come from RIGMA_KEEP_ALIVE_MIN; `env_override` says so, because a
        setting changed here that has no effect would look broken.

        There is NO UI for this route: neither frontend calls it, so the knob
        is reachable only from the API or by hand-editing
        `~/.rigma/settings.json`. This docstring used to reason about "a setting
        the UI changes", which read as if a control existed. See
        `app_settings` for the canonical description of the setting.
        """
        from . import app_settings
        return {"settings": app_settings.load(),
                "idle_unload_minutes": app_settings.idle_unload_minutes(),
                "env_override": os.environ.get("RIGMA_KEEP_ALIVE_MIN")
                not in (None, "")}

    @app.post("/api/settings")
    async def post_settings(body: dict | None = None):
        """Change one server setting. Validated before anything is written."""
        from . import app_settings
        try:
            saved = await asyncio.to_thread(app_settings.save, body or {})
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        return {"settings": saved,
                "idle_unload_minutes": app_settings.idle_unload_minutes(),
                "env_override": os.environ.get("RIGMA_KEEP_ALIVE_MIN")
                not in (None, "")}

    @app.get("/api/server/stats")
    async def server_stats():
        """The usage meter: exactly what the odometer in stats.json stores.

        Nothing is recomputed from the session store — the turn loop already
        counted every completed turn here, including turns from older builds.
        `models` is the same data pre-sorted for a panel (most tokens first);
        the flat fields are kept for the existing UI that reads them.
        """
        def _int(v) -> int:
            try:
                return int(v or 0)
            except (TypeError, ValueError):
                return 0

        try:
            f = st.rigma_home() / "stats.json"
            data = json.loads(f.read_text(encoding="utf-8")) if f.exists() \
                else {}
            if not isinstance(data, dict):
                data = {}
        except Exception:
            data = {}
        by = data.get("by_model")
        turns = data.get("by_model_turns")
        last = data.get("last_used")
        by = by if isinstance(by, dict) else {}
        turns = turns if isinstance(turns, dict) else {}
        last = last if isinstance(last, dict) else {}
        models = [{"model": str(name), "tokens": _int(tok),
                   "turns": _int(turns.get(name)),
                   "last_used": last.get(name)}
                  for name, tok in by.items()]
        models.sort(key=lambda m: m["tokens"], reverse=True)
        return {"total_tokens": _int(data.get("total_tokens")),
                "total_turns": _int(data.get("total_turns")),
                "by_model": by, "by_model_turns": turns,
                "last_used": last, "models": models}

    @app.get("/api/server/log")
    async def server_log(lines: int = 200):
        """A BOUNDED tail of the current engine log.

        IMP-11: the read is bounded by bytes (see server_ops.log_tail_bounded),
        so this no longer pulls a multi-hundred-megabyte log through the event
        loop to show 200 lines. `x-log-truncated` says whether older lines
        exist — a viewer that filters should say "not in this window" rather
        than "not in the log".
        """
        from . import server_ops
        text, truncated = await asyncio.to_thread(
            server_ops.log_tail_bounded, lines)
        return Response(text, media_type="text/plain",
                        headers={**_NO_STORE,
                                 "x-log-truncated": "1" if truncated else "0"})

    @app.get("/api/server/findings")
    async def server_findings():
        """Decisions the engine announced once at load and never repeated.

        Read from the WHOLE log rather than a tail: these land in the first few
        hundred lines of a launch and are long gone by the time anyone looks.
        `cache_reuse is not supported by this context` had appeared fifteen
        times on this machine without ever being shown to anyone.

        A read failure is a 503, not an empty list: "I could not look" and "I
        found nothing" are different answers and only one is reassuring
        (AUDIT F51).

        A17d: the running plan's own weights+KV prediction is passed so the
        VRAM axis is comparable. With no engine running there is no plan, so the
        axis stays `not_comparable` rather than comparing against a bare file
        size (GUIDANCE 5). DR2-1-res: the placement the launch recorded is
        passed with it, so the prediction is device-side and a MoE / spilled
        load is judged instead of suppressed.
        """
        from . import engine_log, server_ops
        try:
            text = await asyncio.to_thread(server_ops.log_text)
        except OSError as e:
            return JSONResponse(
                {"error": f"cannot read the engine log: {e}", "findings": []},
                status_code=503, headers=_NO_STORE)
        s = st.server_running()
        # DR2-2: `planned_vram_mb` can pay a registry parse on a cache miss, and
        # this route is hit by every open tab; keep it off the event loop, as the
        # log read above already is.
        expected = (await asyncio.to_thread(server_ops.planned_vram_mb, s,
                                            registry)
                    if s else None)
        # DR2-1-res: the recorded placement, so the axis can judge a MoE /
        # spilled load on the plan's own device-side figure instead of
        # suppressing it.
        placement = server_ops.recorded_placement(s) if s else None
        return {"findings": engine_log.findings(text,
                                                expected_vram_mb=expected,
                                                expected_placement=placement)}

    @app.get("/api/server/switch-options")
    async def server_switch_options():
        from . import server_ops
        s = st.server_running()
        if s is None:
            return JSONResponse({"error": "not running"}, status_code=404)
        return await asyncio.to_thread(server_ops.switch_options, s, registry)

    @app.post("/api/server/switch")
    async def server_switch(body: dict | None = None):
        from . import server_ops
        model = str((body or {}).get("model", "")).strip()
        if not model:
            return JSONResponse({"error": "model required"}, status_code=400)
        # optional: pin WHICH downloaded quant to load. Without it the resolver
        # chooses, which gave no way to pick between two quants on disk.
        want_quant = str((body or {}).get("quant", "")).strip() or None
        if not switch_lock.acquire(blocking=False):
            return JSONResponse({"error": "a switch is already in progress"},
                                status_code=409)
        try:
            new_state = await asyncio.to_thread(server_ops.perform_switch, model, registry,
                                          quant=want_quant)
            telemetry["tg"] = None
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=502)
        finally:
            switch_lock.release()
        return new_state

    @app.post("/api/server/ctx")
    async def server_ctx(body: dict):
        """Relaunch the running model at a requested context size (owner
        finding 2026-07-18: combos launch at 32K and the UI had no way up)."""
        from . import server_ops
        try:
            want = int(body.get("ctx", 0))
        except (TypeError, ValueError):
            want = 0
        if want < MIN_LAUNCH_CTX:
            return JSONResponse(
                {"error": f"ctx must be at least {MIN_LAUNCH_CTX}"},
                status_code=400)
        s = st.read_state()
        if s is None:
            return JSONResponse({"error": "not running"}, status_code=404)
        # AUDIT F11: docs/audit-2026-09-04-full.md — validate BEFORE the lock.
        # This block does registry loads and a backend probe, both of which
        # raise on a corrupt gpus.json or model spec, and `backend` used to be
        # .strip()ed without a str() coercion, so {"backend": 5} raised
        # AttributeError. Any of those inside the lock leaked it permanently:
        # every engine control 409s forever after, and _ensure_loaded taxes
        # every chat turn and every /v1 request 30s polling a lock nobody
        # holds. The four sibling handlers all acquire immediately before
        # their try/finally; this one now matches them.
        kv = body.get("kv") or None
        if kv is not None and kv not in server_ops.KV_CACHE_TYPES:
            return JSONResponse(
                {"error": f"kv must be one of "
                          f"{', '.join(server_ops.KV_CACHE_TYPES)}"},
                status_code=400)
        backend = str(body.get("backend") or "").strip() or None
        if backend is not None:
            try:
                avail = {b["name"]
                         for b in server_ops.available_backends(registry)}
            except Exception as e:
                return JSONResponse(
                    {"error": f"could not read the backend list: {e}"},
                    status_code=502)
            if backend not in avail:
                return JSONResponse(
                    {"error": f"this GPU cannot run {backend} — it supports "
                              f"{', '.join(sorted(avail)) or 'nothing detected'}"},
                    status_code=400)
        # vision: omit to keep the current setting; it is sticky across
        # relaunches so a ctx change can't silently reload the projector
        vision = body.get("vision")
        vision = None if vision is None else bool(vision)
        if vision is False:
            from .registry import Registry
            try:
                reg = registry if registry is not None else Registry.load()
            except Exception as e:
                return JSONResponse({"error": f"could not read the model "
                                              f"registry: {e}"},
                                    status_code=502)
            if getattr(reg.models.get(s["model"]), "mmproj", None) is None:
                return JSONResponse(
                    {"error": f"{s['model']} has no vision projector — there "
                              "is nothing to turn off"}, status_code=400)
        if not switch_lock.acquire(blocking=False):
            return JSONResponse({"error": "a switch is already in progress"},
                                status_code=409)
        try:
            new_state = await asyncio.to_thread(
                server_ops.perform_switch, s["model"], registry, None, want,
                False, kv, vision, None, backend)
            telemetry["tg"] = None
            _engine_cache.update(at=0.0, data=None)   # AUDIT F10
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=502)
        finally:
            switch_lock.release()
        return new_state

    @app.post("/api/server/unload")
    async def server_unload():
        from . import server_ops
        if not switch_lock.acquire(blocking=False):
            return JSONResponse({"error": "a switch is already in progress"},
                                status_code=409)
        try:
            s = await asyncio.to_thread(server_ops.perform_unload)
            telemetry["tg"] = None
            _engine_cache.update(at=0.0, data=None)   # AUDIT F10
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=409)
        finally:
            switch_lock.release()
        return s

    @app.post("/api/server/load")
    async def server_load():
        from . import server_ops
        if not switch_lock.acquire(blocking=False):
            return JSONResponse({"error": "a switch is already in progress"},
                                status_code=409)
        try:
            s = await asyncio.to_thread(server_ops.perform_load, registry)
            _engine_cache.update(at=0.0, data=None)   # AUDIT F10
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=502)
        finally:
            switch_lock.release()
        return s

    @app.post("/api/server/recalibrate")
    async def server_recalibrate():
        from . import server_ops
        if not switch_lock.acquire(blocking=False):
            return JSONResponse({"error": "a switch is already in progress"},
                                status_code=409)
        try:
            s = await asyncio.to_thread(server_ops.perform_recalibrate, registry)
            telemetry["tg"] = None
            _engine_cache.update(at=0.0, data=None)   # AUDIT F10
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=502)
        finally:
            switch_lock.release()
        return s

    @app.post("/api/workspace/pack")
    async def workspace_pack(body: dict):
        from . import workspace
        folder = str(body.get("folder", "")).strip().strip('"')
        if not folder:
            return JSONResponse({"error": "folder required"}, status_code=400)
        try:
            return await asyncio.to_thread(workspace.pack_folder, folder)
        except workspace.WorkspaceError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    # ---- Hugging Face browser (Bazaar) --------------------------------------

    @app.get("/api/hf/search")
    async def hf_search(q: str = ""):
        from . import hangar
        from . import hf_browse
        if not q.strip():
            return []
        try:
            return await asyncio.to_thread(hf_browse.search, q.strip())
        except hangar.HangarError as e:
            return JSONResponse({"error": str(e)}, status_code=502)

    @app.get("/api/hf/repo")
    async def hf_repo(id: str, kv: str = "", vision: int = 1,
                      grow: str = "speed"):
        """The same table the Models page shows, BEFORE anything is downloaded —
        header read over a ranged request, so it costs megabytes not gigabytes.
        Takes the explorer's knobs so the preview cannot disagree with the
        post-add view."""
        from . import hangar
        from . import hf_browse
        bad = _bad_kv(kv)
        if bad:
            return JSONResponse({"error": bad}, status_code=400)
        prof = await asyncio.to_thread(_profile_for_fit)
        try:
            return await asyncio.to_thread(
                lambda: hf_browse.inspect_repo(id, registry, prof, kv=kv,
                                               vision=bool(vision), grow=grow))
        except hangar.HangarError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.post("/api/hf/add")
    async def hf_add(body: dict):
        from . import hangar
        from . import hf_browse
        repo = str(body.get("repo", "")).strip()
        if not repo:
            return JSONResponse({"error": "repo required"}, status_code=400)
        try:
            spec = await asyncio.to_thread(hf_browse.add_model, repo, registry)
        except hangar.HangarError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        return {"slug": spec.slug, "capabilities": spec.capabilities}

    # ---- model manager (Hangar) ---------------------------------------------

    # Hardware profile for the Models page's fit verdicts. Cached: this page
    # polls every 1.5s while a pull runs, and probing costs ~40ms of subprocess
    # work that cannot change meaningfully between two polls.
    _fit_profile: dict = {"at": 0.0, "prof": None}

    def _profile_for_fit():
        if _fit_profile["prof"] is not None and _now() - _fit_profile["at"] < 20:
            return _fit_profile["prof"]
        try:
            from .probe import probe_hardware
            from .registry import Registry
            from .server_ops import _free_current
            reg = registry if registry is not None else Registry.load()
            prof = probe_hardware(reg.gpus)
            # pressing `run` SWITCHES model (the current one unloads first), so
            # credit the loaded model's RAM back — otherwise everything reads
            # "too big" purely because an engine is already resident
            prof = _free_current(prof, st.read_state() or {}, reg)
            _fit_profile.update(at=_now(), prof=prof)
            return prof
        except Exception:
            _log.exception("models: hardware probe failed; fit omitted")
            return None

    def _bad_kv(kv: str):
        """The explorer takes ONE cache type. K and V are always the same —
        ComboFlags._symmetric_kv enforces it. Not because fused flash-attention
        universally needs ctk == ctv (Vulkan at 87268f77 accepts a mixed pair;
        the CUDA/HIP path does not, and Rigma runs both), but because `-fa on`
        degrades to CPU attention silently when a pair is unsupported. Accepting
        "q8_0,q4_0" and normalising it silently would show a verdict for a
        configuration rigma will not run."""
        if "," in kv:
            return ("K and V always use the same cache type here — a mixed pair "
                    "is not fused on every backend Rigma runs. Pass one of: "
                    + ", ".join(server_ops_kv_types()))
        if kv and kv not in server_ops_kv_types():
            return "kv must be one of " + ", ".join(server_ops_kv_types())
        return None

    def server_ops_kv_types():
        from . import server_ops
        return server_ops.KV_CACHE_TYPES

    @app.get("/api/models")
    async def models_list(kv: str = "", vision: int = 1, grow: str = "speed"):
        """`kv`, `vision` and `grow` are the explorer's knobs — see
        resolve.quant_verdicts. They only change what the fit math ASSUMES;
        nothing is launched or written, so the page can be driven freely."""
        from . import hangar
        bad = _bad_kv(kv)
        if bad:
            return JSONResponse({"error": bad}, status_code=400)
        prof = await asyncio.to_thread(_profile_for_fit)
        out = await asyncio.to_thread(
            lambda: hangar.list_models(registry, prof, kv=kv,
                                       vision=bool(vision), grow=grow))
        out["config"] = {"kv": kv, "vision": bool(vision), "grow": grow}
        now = _now()

        def _with_rate(item):
            p = item.get("pull")
            if p and p.get("status") == "downloading":
                done = hangar.pull_progress(item["file"], item["bytes"])
                prev = pull_samples.get(item["file"])   # ~1.5s between polls
                bps = ((done - prev[1]) / (now - prev[0])
                       if prev and now > prev[0] and done >= prev[1] else None)
                pull_samples[item["file"]] = (now, done)
                eta = int((item["bytes"] - done) / bps) if bps and bps > 0 \
                    else None
                item["pull"] = {**p, "done": done, "bps": bps, "eta": eta}
            elif p is None:
                pull_samples.pop(item["file"], None)

        for m in out["models"]:
            for q in m["quants"]:
                _with_rate(q)
            if m.get("mmproj"):
                _with_rate(m["mmproj"])
        return JSONResponse(out, headers=_NO_STORE)

    @app.post("/api/models/install")
    async def models_install(body: dict):
        from . import hangar
        path = str(body.get("path", "")).strip().strip('"')
        if not path:
            return JSONResponse({"error": "path required"}, status_code=400)
        try:
            spec = await asyncio.to_thread(hangar.install_model, path,
                                           body.get("attach_to") or None)
        except hangar.HangarError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        return {"slug": spec.slug, "capabilities": spec.capabilities}

    @app.post("/api/models/upload")
    async def models_upload(request: Request, filename: str = "",
                            attach_to: str = ""):
        """Drag-drop install: raw body stream (no multipart dependency)."""
        from pathlib import Path as _P

        from . import hangar
        name = _P(filename).name        # strips any path-traversal attempt
        if not name.lower().endswith(".gguf"):
            return JSONResponse({"error": "only .gguf files can be installed"},
                                status_code=400)
        if len(split_parts(name)) > 1:
            # one part alone cannot be installed, so refuse before the upload
            return JSONResponse(
                {"error": "a split model is installed by path, with all of its "
                          "parts beside the -00001-of- file"}, status_code=400)
        inbox = hangar.rigma_home() / "custom" / "incoming"
        inbox.mkdir(parents=True, exist_ok=True)
        # AUDIT F39: docs/audit-2026-09-04-full.md — this reads the raw body via
        # request.stream(), so FastAPI never checks Content-Type and nothing
        # bounded the write: an unattended POST could fill the volume the models
        # and the sessions live on. Declare the size, and stop the moment the
        # body disagrees with the declaration.
        declared = request.headers.get("content-length")
        if declared is None or not declared.strip().isdigit():
            return JSONResponse(
                {"error": "a Content-Length is required to upload a model"},
                status_code=411)
        size = int(declared)
        if size <= 0 or size > UPLOAD_MAX_BYTES:
            return JSONResponse(
                {"error": f"upload is {size} bytes; the limit is "
                          f"{UPLOAD_MAX_BYTES} ({UPLOAD_MAX_BYTES // 2**30}GB)"},
                status_code=413)
        try:
            free = shutil.disk_usage(inbox).free
        except OSError:
            free = None
        if free is not None and size + UPLOAD_FREE_MARGIN_BYTES > free:
            return JSONResponse(
                {"error": f"not enough free space: {size // 2**20}MB incoming, "
                          f"{free // 2**20}MB free"}, status_code=507)
        tmp, staged = inbox / (name + ".part"), inbox / name
        try:
            written = 0
            with open(tmp, "wb") as f:
                async for chunk in request.stream():
                    written += len(chunk)
                    if written > size:
                        return JSONResponse(
                            {"error": "the upload sent more than its declared "
                                      "Content-Length; nothing was installed"},
                            status_code=413)
                    await asyncio.to_thread(f.write, chunk)   # GBs: don't block
            os.replace(tmp, staged)
            spec = await asyncio.to_thread(hangar.install_model, staged,
                                           attach_to or None)
        except hangar.HangarError as e:
            staged.unlink(missing_ok=True)
            return JSONResponse({"error": str(e)}, status_code=400)
        finally:
            tmp.unlink(missing_ok=True)
        return {"slug": spec.slug, "capabilities": spec.capabilities}

    @app.post("/api/models/{slug}/pull")
    async def models_pull(slug: str, body: dict):
        from . import hangar
        try:
            return hangar.start_pull(slug, str(body.get("file", "")), registry)
        except hangar.HangarError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.delete("/api/models/{slug}/files/{file}")
    async def models_delete_file(slug: str, file: str):
        from . import hangar
        try:
            await asyncio.to_thread(hangar.delete_file, slug, file, registry)
        except hangar.HangarError as e:
            return JSONResponse({"error": str(e)}, status_code=409)
        return {"ok": True}

    @app.delete("/api/models/{slug}")
    async def models_delete(slug: str):
        from . import hangar
        try:
            await asyncio.to_thread(hangar.delete_model, slug, registry)
        except hangar.HangarError as e:
            return JSONResponse({"error": str(e)}, status_code=409)
        return {"ok": True}

    @app.post("/api/models/{slug}/defaults")
    async def models_set_defaults(slug: str, body: dict):
        """Pin how this model comes up. Send only the fields you mean to set;
        send null to clear one."""
        # D2: `backend` belongs here — `LaunchDefaults` stores it and the
        # launcher consumes it, so leaving it out of the allowlist made a
        # per-model compute backend silently unsettable over HTTP.
        # C10: `batch`/`ubatch`/`ngl` likewise — Rigma could already EMIT
        # `-b`/`-ub`/`-ngl` but no caller could ask for them, so the owner could
        # not launch a model at a chosen batch/ubatch/ngl. `ubatch > batch` is
        # refused by the SERVER (HangarError -> 400, "ubatch {ub} exceeds batch
        # {b}: the server refuses a physical batch larger than the logical
        # batch"), NOT by the engine: at mainline b9867 src/llama-context.cpp:207
        # llama.cpp CLAMPS it (`cparams.n_ubatch = std::min(cparams.n_batch,
        # ...)`), so a launched engine would silently run the smaller physical
        # batch. The 400 rejects the pair rather than let the requested `-ub` be
        # silently ignored.
        allowed = {"quant", "ctx", "kv", "vision", "spec_type", "spec_n_max",
                   "spec_draft", "spec_conf_min", "spec_p_min",
                   "backend", "batch", "ubatch", "ngl"}
        fields = {k: v for k, v in (body or {}).items() if k in allowed}
        if not fields:
            return JSONResponse(
                {"error": f"nothing to set — expected any of "
                          f"{', '.join(sorted(allowed))}"}, status_code=400)
        if fields.get("kv") and fields["kv"] not in server_ops.KV_CACHE_TYPES:
            return JSONResponse(
                {"error": f"kv must be one of "
                          f"{', '.join(server_ops.KV_CACHE_TYPES)}"},
                status_code=400)
        from . import hangar
        try:
            spec = await asyncio.to_thread(
                hangar.set_launch_defaults, slug, registry, **fields)
        except hangar.HangarError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        # the registry holds specs in memory; reload so the next launch sees it
        if registry is not None and slug in registry.models:
            registry.models[slug] = spec
        return {"slug": slug,
                "launch": spec.launch.model_dump() if spec.launch else None}

    @app.get("/api/models/{slug}/defaults")
    async def models_get_defaults(slug: str):
        """How this model comes up, and whether it ever has.

        D2: the only defaults route was a POST, so a dialog could WRITE a
        default but had no way to show what was already pinned (the GET answered
        405). `first_load` is the honest first-load signal: `last_used` is
        written per completed turn, so the flag says "nothing is pinned AND this
        model has never finished a turn" — the evidence, with `last_used`
        beside it so the caller can apply its own rule.
        """
        from .registry import Registry
        reg = registry if registry is not None else await asyncio.to_thread(
            Registry.load)
        spec = reg.models.get(slug)
        if spec is None:
            return JSONResponse({"error": f"unknown model: {slug}"},
                                status_code=404)
        last_used = await asyncio.to_thread(_model_last_used)
        stamp = last_used.get(slug)
        return {"slug": slug,
                "launch": spec.launch.model_dump() if spec.launch else None,
                # a registry model's launch settings are hand-authored and the
                # POST refuses to overwrite them (owner decision) — the dialog
                # keeps Save live so the server's own 400 sentence is shown
                # verbatim (OD-11)
                "custom": spec.custom,
                "last_used": stamp,
                "first_load": spec.launch is None and stamp is None}

    @app.post("/api/models/{slug}/reprobe")
    async def models_reprobe(slug: str):
        """Re-read the gguf and correct the stored geometry/capabilities.

        Explicit because it may cost a ranged header read over the network —
        the automatic heal on registry load is local-file-only on purpose."""
        from . import hangar
        try:
            spec = await asyncio.to_thread(hangar.reprobe, slug)
        except hangar.HangarError as e:
            return JSONResponse({"error": str(e)}, status_code=409)
        return {"slug": spec.slug, "capabilities": spec.capabilities,
                "n_layers": spec.n_layers,
                "full_attn_layers": spec.full_attn_layers,
                "mtp_layers": spec.mtp_layers, "params": spec.params,
                "has_template": spec.has_template}

    @app.post("/api/models/{slug}/rename")
    async def models_rename(slug: str, body: dict):
        from . import hangar
        try:
            spec = await asyncio.to_thread(hangar.rename_model, slug,
                                           str(body.get("slug", "")))
        except hangar.HangarError as e:
            return JSONResponse({"error": str(e)}, status_code=409)
        return {"slug": spec.slug}

    @app.patch("/api/models/{slug}")
    async def models_patch(slug: str, body: dict):
        from . import hangar
        try:
            spec = hangar.patch_capabilities(
                slug, list(body.get("capabilities", [])))
        except hangar.HangarError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        return {"slug": spec.slug, "capabilities": spec.capabilities}

    @app.get("/api/rag/status")
    async def rag_status():
        from . import rag
        port = rag.recorded_sidecar_port()
        health = rag.sidecar_health(port) if port else None
        return {"running": health is not None, "health": health,
                "sources": rag.load_sources(),
                "indexing": ingest_state["busy"], "error": ingest_state["error"]}

    @app.get("/api/rag/discover")
    async def rag_discover(deep: bool = False):
        """Folders worth indexing, so the Grounding card can offer them.

        Threaded: raggity walks the disk for up to a second and a half, and this
        server is single-worker — doing that on the event loop would stall every
        streaming turn, which is the defect F10/F13 were about.
        """
        from . import rag
        return await asyncio.to_thread(rag.discover, deep)

    @app.delete("/api/rag/sources")
    async def rag_remove_source(body: dict):
        from . import rag
        path = str((body or {}).get("path", "")).strip()
        srcs = rag.remove_source(path)
        return {"sources": srcs}

    @app.post("/api/rag/sources")
    async def rag_add_source(body: dict):
        from pathlib import Path
        from . import rag
        path = str(body.get("path", "")).strip()
        if not path or not Path(path).exists():
            return JSONResponse({"error": f"path does not exist: {path}"},
                                status_code=400)
        srcs = rag.add_source(path)
        ingest_state["busy"], ingest_state["error"] = True, ""

        async def _ingest():
            try:
                await asyncio.to_thread(rag.ingest)
            except Exception as e:
                ingest_state["error"] = str(e)
            finally:
                ingest_state["busy"] = False

        task = asyncio.get_running_loop().create_task(_ingest())
        ingest_tasks.add(task)          # asyncio keeps only a weak ref
        task.add_done_callback(ingest_tasks.discard)
        return JSONResponse({"sources": srcs, "indexing": True}, status_code=202)

    @app.post("/api/rag/reindex")
    async def rag_reindex():
        """OD-3 option 2: rebuild the whole index, on the owner's explicit click.

        A TRUE rebuild, not an incremental re-ingest: `rag.rebuild_index` stops
        the recorded sidecar, deletes the index directory, then ingests. That is
        what evicts rows embedded before the R3-11 credential `exclude` list
        existed — regenerating the config only changes future ingests.

        NOTHING here runs automatically (no timer, no startup hook). Re-reading
        the owner's documents is the owner's decision (§0.8), so this route is
        reachable only by an explicit POST.
        """
        from . import rag
        if ingest_state["busy"]:
            # Refuse rather than queue. A second rebuild would race the first
            # one's rmtree/ingest over the same index directory, and two
            # concurrent ingests into one lancedb path risk corrupting it — so
            # this is a 409, not a "started anyway".
            return JSONResponse(
                {"error": "an index build is already running",
                 "indexing": True}, status_code=409)
        if rag.raggity_cmd() is None:
            # Checked BEFORE starting the task so a missing raggity is a 400
            # with the install hint, not a 500 or a background error nobody
            # sees. The same sentence `rag.rebuild_index` raises.
            return JSONResponse({"error": rag.RAGGITY_MISSING_MSG},
                                status_code=400)
        ingest_state["busy"], ingest_state["error"] = True, ""

        async def _reindex():
            try:
                await asyncio.to_thread(rag.rebuild_index)
            except Exception as e:
                ingest_state["error"] = str(e)
            finally:
                ingest_state["busy"] = False

        # Threaded, exactly like the add-source route: the rebuild runs a
        # blocking raggity subprocess, and this server is single-worker — doing
        # that on the event loop would stall every streaming turn (F10/F13).
        task = asyncio.get_running_loop().create_task(_reindex())
        ingest_tasks.add(task)          # asyncio keeps only a weak ref
        task.add_done_callback(ingest_tasks.discard)
        return JSONResponse({"indexing": True}, status_code=202)

    # A prompt typed while a reply is still streaming. Held in MEMORY on
    # purpose: the session file is being written by the in-flight turn, so a
    # queue stored there loses the race against that turn's own save — and a
    # prompt waiting behind a generation means nothing once the server has
    # restarted.
    #
    # D3a: `_streaming` itself is the module-level `STREAMING` set (so a route
    # can report it and a test can seed it); this local alias keeps the routes'
    # closure cells exactly as they were.
    _streaming = STREAMING
    _queued: dict[str, list] = {}
    # R3-5: how many prompts one chat may have waiting behind its running reply.
    # The queue is in memory only, so an unbounded one is a memory leak a client
    # can drive; and because a dropped prompt is silent, the cap has to be
    # enforced at the door with a refusal rather than by discarding later.
    _QUEUE_MAX = 32
    # session id -> the Event that stops the turn running in it. A THREADING
    # event, not an asyncio one: the chat route sets it from the event loop and
    # an external backend's adapter reads it on the worker thread the turn
    # actually runs on, so the two have to meet on something both can touch.
    _cancels: dict[str, threading.Event] = {}

    # R6-ACP-APPROVE: session id -> the ONE permission request that session is
    # waiting on, if any.
    #
    # WHY THIS EXISTS AT ALL. `mcode exec` has no interaction host, so when `smart`
    # decided to ask, nobody could answer and mcode's own guard then refused to start
    # another session — the chat was blocked PERMANENTLY (R5-MCODE-DEADEND). Over ACP
    # the server asks and WAITS, so the answer has to come from somewhere: from the
    # user, through the UI.
    #
    # The two sides are on DIFFERENT THREADS — the ACP client's reader thread blocks
    # inside the request handler, and the answer arrives on the event loop from an HTTP
    # route — so the handshake is a `threading.Event` plus a slot, exactly like
    # `_cancels` above and for the same reason.
    #
    # ONE slot per session, not a queue: mcode asks one question at a time and blocks
    # until it is answered, so a second pending request for the same session cannot
    # exist. Keying by session is what lets the route refuse an answer that belongs to
    # a different chat, which a global slot would have silently accepted.
    _approvals: dict[str, dict] = {}

    # OD12-n2. A QUESTION cannot use the per-session slot above: ACP mints no id
    # for an elicitation, so serve.py mints one, and two questions in flight for
    # one session would overwrite each other there (and the first handler's
    # `finally` would pop the second's slot). Question slots are keyed by that
    # minted request id instead, and the route finds them by it. A permission
    # keeps its per-session `_approvals` slot, unchanged.
    _questions: dict[str, dict] = {}

    # How long the reader thread waits for the user before giving up. Bounded because
    # an unbounded wait is worse than a decline: the client's reader thread is blocked
    # for the whole time, so a UI that never answers would wedge the transport rather
    # than the one turn. On expiry the request is DECLINED, not left unanswered —
    # mcode waits forever on silence.
    _APPROVAL_WAIT_SECS = 120.0

    # How long a control-plane operation may take. It is a handshake plus one request
    # on a fresh process, not a turn, so a minute is generous — and a BOUNDED wait
    # matters because the route is awaited by a panel that is drawing itself, and an
    # unbounded one would leave the UI spinning forever.
    _CONTROL_TIMEOUT_SECS = 60.0

    def _apply_skill(text: str) -> str:
        """`/name` (or `/skill:name`) pulls a global skill in front of the ask.

        A message that merely STARTS with a slash and names no skill is left
        exactly as typed — a path like /etc/hosts, or a bare "/", is ordinary
        text, not a failed command. get_skill rejects any name that isn't a
        plain filename, so "/../secret" reads nothing."""
        t = text.strip()
        if not t.startswith("/"):
            return text
        rest = t[1:]
        if rest[:6].lower() == "skill:":
            rest = rest[6:]
        # A skill name may contain spaces, so try the WHOLE remainder as a
        # name before splitting: "/My Skill" is an invocation with no ask.
        head, _, tail = rest.partition(" ")
        for name, ask in ([(rest, "")] + ([(head, tail)] if tail else [])):
            content = skills.get_skill(name)
            if content is None:
                continue
            name, ask = name.strip(), ask.strip()
            return (f"--- SKILL: {name} ---\n{content}\n--- END SKILL ---\n\n"
                    + (ask or f"Apply the '{name}' skill above."))
        return text

    @app.post("/api/sessions/{sid}/chat")
    async def chat_turn(sid: str, body: dict):
        activity["last"] = _now()   # keep-alive
        await _ensure_loaded()      # reload if idle-unloaded
        s = await asyncio.to_thread(sessions.load, sid)
        if s is None:
            return JSONResponse({"error": "no such session"}, status_code=404)
        # AUDIT 03-5: a session an ACTIVE run is driving is not a normal chat.
        # A run reaches _llm_turn through _drain_turn directly, so it never
        # joins `_streaming`; without this guard the owner could type into the
        # run's chat and two agent loops would share one transcript — the
        # chat's model fed the run's driving lines, the run's action audit
        # crediting the chat's tool calls, and the run's unguarded save able to
        # drop the chat's message.
        if s.get("run_id"):
            from . import runs as _runs
            _r = await asyncio.to_thread(_runs.load, str(s["run_id"]))
            if _r is not None and _r.get("status") in ("running", "paused"):
                return JSONResponse(
                    {"error": "this chat is being driven by an autonomous run "
                              "— stop the run first"}, status_code=409)
        # Which agent backend runs this turn. Only the built-in can run one
        # today, and `resolve` REFUSES rather than quietly running the native
        # loop: a session that asked for another harness and silently got the
        # built-in would be a lie the user cannot see from the output.
        try:
            _harness.resolve(s.get("harness"), port=upstream_port)
        except _harness.HarnessError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        message = body.get("message")
        if isinstance(message, str):
            message = _apply_skill(message)

        def _has_img(content):
            return (isinstance(content, list) and
                    any(isinstance(p, dict) and p.get("type") == "image_url"
                        for p in content))

        has_image = _has_img(message) or any(
            _has_img(m.get("content")) for m in s.get("messages", []))
        if has_image:
            caps = None   # None = capabilities unknown (stale cache etc.)
            try:
                from .registry import Registry
                reg = registry if registry is not None else Registry.load()
                caps = reg.models[(st.read_state() or {}).get("model", "")
                                  ].capabilities
            except Exception:
                caps = None
            # only block when we POSITIVELY know the model lacks vision;
            # unknown -> pass through and let the engine answer honestly
            if caps is not None and "vision" not in caps:
                return JSONResponse(
                    {"error": "this model can't see images — switch to a "
                              "vision-capable model (⚙ → Server) or "
                              "delete the image message"},
                    status_code=400)
        # Queued AFTER the vision guard above, so a queued message is held to
        # the same rules as an immediate one, and BEFORE it joins the history,
        # so the transcript keeps the order the model actually saw.
        #
        # AUDIT 01-2: the claim below sits in the SAME synchronous stretch as
        # this test, with no await between them. It used to live inside
        # `_drain`, and Starlette runs a response's body iterator in a separate
        # task when the ASGI spec_version is below 2.4 (uvicorn advertises
        # 2.3), so a second request could run its whole endpoint, see an empty
        # set, and start a concurrent turn for the same chat.
        cancel = threading.Event()

        def _release_claim(dropped: bool = False) -> None:
            # Identity-guarded: by the time a never-started generator is
            # finalised a later turn may already own this sid, and releasing
            # THAT claim would let a third request run alongside it.
            if _cancels.get(sid) is not cancel:
                return
            _streaming.discard(sid)
            _cancels.pop(sid, None)
            if dropped:
                # The only generator that could have delivered these is this one,
                # so they are going. That is correct when the reader STOPPED the
                # turn — they walked away from the reply these were queued behind
                # — and wrong when the turn FAILED, because then nothing was
                # declined and the prompt was still wanted. R3-5: this used to
                # run on every unwind, so an engine error deleted prompts the
                # user had just been told were "queued behind the running reply".
                _queued.pop(sid, None)

        # R3-5: the queue was unbounded and in memory only. A client that keeps
        # typing during a long turn grows the server's memory without limit, and
        # the prompts are lost on restart. A cap is the honest bound; refusing is
        # better than accepting a prompt that will never be delivered.
        # R3-CHAT-1: this guard was `if message and sid in _streaming`, and the
        # `message` half is what made it bypassable. `regenerate` and the
        # queued-prompt replay both call this endpoint with NO message — a
        # continuation of an existing transcript — so `message` is falsy for the
        # exact callers that must not start a second turn. Measured: two
        # concurrent `{"message": null}` requests on one session both passed,
        # both reached `_cancels[sid] = cancel`, and the second overwrote the
        # first's cancel token. The first turn then became unstoppable by the
        # Stop button (the UI cancels the token it last saw, which was the
        # second's), and two agent loops shared one transcript — the same
        # interleaving AUDIT 03-5 closed for autonomous runs, reached through the
        # other door.
        #
        # The queue below is for a NEW prompt typed while a reply is streaming;
        # a continuation cannot be queued, because it is not a new instruction,
        # it is the same turn's next step. So it is refused, and the caller
        # retries once the reply lands.
        if sid in _streaming:
            if not message:
                return JSONResponse(
                    {"error": "this chat is already producing a reply — wait for "
                              "it to finish before continuing it"},
                    status_code=409)
            q = _queued.setdefault(sid, [])
            if len(q) >= _QUEUE_MAX:
                return JSONResponse(
                    {"error": f"this chat already has {_QUEUE_MAX} prompts queued "
                              "behind the running reply — wait for it to finish"},
                    status_code=429)
            q.append(message)

            async def _ack():
                yield _sse({"queued": len(_queued[sid]),
                            "note": "queued behind the running reply"},
                           event="info")
            return StreamingResponse(_ack(), media_type="text/event-stream",
                                     headers=_NO_STORE)
        if not s["messages"] and not message:
            return JSONResponse({"error": "session has no messages"},
                                status_code=400)
        _streaming.add(sid)
        _cancels[sid] = cancel
        try:
            if message:
                s["messages"].append({"role": "user", "content": message})
                if s.get("title") == "New chat":
                    title = message if isinstance(message, str) else next(
                        (p.get("text", "") for p in message
                         if isinstance(p, dict)
                         and p.get("type") == "text"), "chat")
                    s["title"] = str(title)[:40]
                await asyncio.to_thread(sessions.save, s)
            # Grounded chat (owner rework 2026-07-21): grounding no longer
            # swaps the pipeline for a single-shot sidecar Q&A box (last
            # message only, no history, no tools, no follow-ups — never used
            # once since it was built). It now means a NORMAL conversation with
            # the sidecar up and search_my_documents advertised, so the model
            # pulls document passages mid-chat when it needs them. A dead
            # sidecar degrades to plain chat — grounding must never kill the
            # conversation.
            if s.get("use_rag"):
                from . import rag
                s["use_tools"] = True         # the tool IS the grounding
                await asyncio.to_thread(sessions.save, s)
                try:
                    await asyncio.to_thread(rag.ensure_sidecar)
                except Exception as e:
                    _log.warning("grounded chat: sidecar unavailable (%s)", e)
        except BaseException:
            _release_claim()   # the claim must not outlive a failed request
            raise

        async def _drain():
            """This turn, then anything typed while it was running.

            The empty-queue check and the discard below sit in one unbroken
            stretch of synchronous code: asyncio only switches coroutines at
            an await, so no request can slip in between "queue is empty" and
            "no longer streaming" and have its prompt silently dropped."""
            _cancelled = False
            try:
                cur, cont = s, bool(body.get("continue"))
                while True:
                    async for chunk in _llm_turn(cur, cont=cont, cancel=cancel):
                        yield chunk
                    # A stop ends the WHOLE drain, not just the turn it landed
                    # in. Anything typed while that turn ran was queued behind a
                    # reply the reader then cancelled, and running it now would
                    # answer a question they had already walked away from.
                    if cancel.is_set():
                        _cancelled = True
                        break
                    pending = _queued.get(sid)
                    if not pending:
                        break
                    nxt = pending.pop(0)
                    cur = await asyncio.to_thread(sessions.load, sid) or cur
                    cur["messages"].append({"role": "user", "content": nxt})
                    await asyncio.to_thread(sessions.save, cur)
                    cont = False       # a queued prompt is a new turn
                    yield _sse({"note": "starting the queued prompt"},
                               event="info")
            finally:
                # R3-5: the queued prompts are discarded ONLY when the reader
                # stopped the turn. On any other unwind — an engine error, a
                # cancellation of this task — the prompts were neither delivered
                # nor declined, so they stay queued and the next turn in this chat
                # picks them up. Discarding them here is what made an engine error
                # delete prompts the user had just been told were queued.
                _release_claim(dropped=_cancelled)

        # The background task is the safety net for a body iterator that is
        # cancelled before it ever runs (an immediate client disconnect):
        # without it the claim would leak and every later send would queue
        # forever. `_release_claim` is identity-guarded, so it is a no-op on
        # the normal path where `_drain`'s finally already released. It drops the
        # queue because the reader is GONE — there is nobody left to want those
        # prompts, which is the same reason a stop drops them.
        return StreamingResponse(_drain(), media_type="text/event-stream",
                                 headers=_NO_STORE,
                                 background=BackgroundTask(_release_claim, True))

    @app.post("/api/sessions/{sid}/stop")
    async def stop_chat(sid: str):
        """Stop the turn running in this chat.

        Only sets an event; the work of stopping belongs to the backend's
        adapter, because only it knows what stopping MEANS there — for MiniMax
        Code it is killing a process, which is also what takes its subagents
        with it, and for the native loop it is declining to start another round.

        `stopped` says whether anything was actually running. A stop that
        reports success when there was nothing to stop teaches a UI to lie.
        """
        ev = _cancels.get(sid)
        if ev is None:
            return {"ok": True, "stopped": False}
        ev.set()
        return {"ok": True, "stopped": True}

    @app.post("/api/sessions/{sid}/approval")
    async def answer_approval(sid: str, body: dict):
        """Answer the permission request this chat is waiting on.

        R6-ACP-APPROVE. The ACP server asks and WAITS, so an unanswered request does
        not fail the turn — it wedges the transport, because the client's reader thread
        is blocked inside the request handler. This is the other half of that
        handshake: the reader thread waits on an Event, and this route sets it.

        THE REQUEST ID IS REQUIRED AND CHECKED. A UI can hold a stale card — the turn
        may have been stopped, or the request may have timed out — and answering by
        session alone would apply a decision to a DIFFERENT question than the one the
        user was looking at. So a mismatch is refused with 409 rather than accepted,
        which is the difference between "your answer was applied" and "an answer was
        applied to something".

        `allow` is the decision. Anything that is not a true boolean is refused: a
        string "false" is truthy in Python, and granting permission from a typo is the
        one failure here that cannot be taken back.

        B4: `answer` is the same round-trip for an elicitation (`ask_user`). It is an
        object, not a boolean, so it is validated as one, and the slot's `kind` keeps
        the two from being answered through each other's card.
        """
        allow = body.get("allow")
        answer = body.get("answer")
        # B4: this is now the ONE decision route, because a question and a
        # permission are the same round-trip on the same channel. `answer` is an
        # elicitation's content object; `allow` is a permission's boolean. Exactly
        # one of them must be present and well-typed — a truthy non-boolean must
        # never grant permission, and a non-object answer must never be accepted
        # as one.
        if answer is not None:
            if not isinstance(answer, dict):
                return JSONResponse(
                    {"error": "answer: must be an object"}, status_code=400)
        elif not isinstance(allow, bool):
            return JSONResponse(
                {"error": "allow: must be true or false"}, status_code=400)
        request_id = str(body.get("requestId") or "")
        # OD12-n2: a QUESTION slot is found by its own REQUEST ID, not by session,
        # so two questions in flight for one session cannot overwrite each other.
        # A permission keeps its per-session `_approvals` slot, unchanged.
        if answer is not None:
            slot = _questions.get(request_id) if request_id else None
            # OD12N2-n1: the id alone is not enough — the slot also names the
            # session whose turn asked. An answer for session A arriving on session
            # B's route is refused (409, the same "not waiting" refusal the base's
            # per-session lookup gave), so the scoping check the request id does not
            # carry is not dropped. `serve.py`'s comment at the `_approvals`
            # declaration is the rule: keying by session is what refuses an answer
            # that belongs to a different chat.
            if slot is not None and slot.get("sid") != sid:
                slot = None
        else:
            slot = _approvals.get(sid)
        if slot is None:
            return JSONResponse(
                {"error": ("this chat is not waiting on a question"
                           if answer is not None else
                           "this chat is not waiting on a permission request")},
                status_code=409)
        if request_id and request_id != slot.get("requestId"):
            return JSONResponse(
                {"error": "that request is no longer the one being waited on"},
                status_code=409)
        if answer is not None:
            if slot.get("kind") != "question":
                return JSONResponse(
                    {"error": "this chat is waiting on a permission request, "
                              "not a question"}, status_code=409)
            # OD-12: the answer and the timeout are decided under the SAME lock, so
            # only one of them can win. A click that arrives after the handler has
            # claimed the expiry is refused rather than accepted for a question the
            # server has already declined and reported as `decision: "expired"`.
            with slot["lock"]:
                if slot.get("expired"):
                    return JSONResponse(
                        {"error": "that question's window has closed"},
                        status_code=409)
                slot["answer"] = answer
                slot["event"].set()
            return {"ok": True, "requestId": slot.get("requestId"),
                    "allow": allow, "answer": answer}
        else:
            if slot.get("kind") == "question":
                return JSONResponse(
                    {"error": "this chat is waiting on a question, not a "
                              "permission request"}, status_code=409)
            slot["allow"] = allow
        slot["event"].set()
        return {"ok": True, "requestId": slot.get("requestId"),
                "allow": allow, "answer": answer}

    @app.post("/api/sessions/{sid}/control")
    async def control_plane(sid: str, body: dict):
        """Perform ONE operation on this chat's mcode control plane.

        R6-ACP-CONTROL. The queue, the goal, steering and the delegation tree were all
        READABLE before this and none of them was INVOCABLE: every one arrived as a
        notification, so the panel could draw them and a user could not touch them. A
        control plane you can only watch is not a control plane.

        ACP ONLY, and the refusal is explicit. `exec` projects a single turn and holds no
        session, so there is nothing to steer and no queue to add to. Silently doing
        nothing would be worse than refusing, because the UI would show a control that
        appeared to work.

        The operation names are validated against the adapter's own allowlist BEFORE any
        process is opened. An HTTP body supplies the name, so this is also what stops a
        request from naming an arbitrary protocol method — including `session/prompt`,
        which would be a model turn smuggled through a control route.
        """
        op = str(body.get("op") or "")
        params = body.get("params") if isinstance(body.get("params"), dict) else {}
        s = await asyncio.to_thread(sessions.load, sid)
        if not s:
            return JSONResponse({"error": "no such chat"}, status_code=404)
        if str(s.get("harness") or "") != "mcode":
            return JSONResponse(
                {"error": "this chat is not an mcode chat"}, status_code=409)
        if str(s.get("mcode_transport") or "exec") != "acp":
            return JSONResponse(
                {"error": "the control plane needs the acp transport; this chat runs "
                          "on exec, which holds no session",
                 "transport": str(s.get("mcode_transport") or "exec")},
                status_code=409)
        backend_session = str(
            (s.get("harness_sessions") or {}).get("mcode") or "")
        # Validated here as well as in the adapter, so an unknown operation is a 400
        # rather than a 200 carrying an error field — the caller sent a bad request.
        # Imported here rather than at module scope for the same reason every other
        # adapter is reached through `_harness.resolve`: one backend's import cost should
        # not be paid by a UI that never selects it.
        #
        # NOTE: by this point `harness == "mcode"` has already been established, so the
        # deferral buys nothing for THIS request. It is kept because the import is
        # genuinely optional for the rest of the module, and an ImportError here is not
        # swallowed — it surfaces as a 500, which is the honest outcome for "the adapter
        # is broken" rather than a status code pretending the request was at fault.
        from . import harness_mcode

        why = harness_mcode.control_op_error(op, params)
        if why:
            return JSONResponse({"error": why, "ops": list(harness_mcode.CONTROL_OPS)},
                                status_code=400)
        exe = harness_mcode.bin_path() or ""
        out = await asyncio.to_thread(
            harness_mcode.drive_control, op, params, exe=exe,
            session_id=backend_session,
            cwd=str(s.get("workspace") or ""),
            timeout=_CONTROL_TIMEOUT_SECS)
        if not out.get("ok"):
            return JSONResponse({"error": out.get("error") or "control failed",
                                 "op": op}, status_code=502)
        return {"ok": True, "op": op, "result": out.get("result")}

    # ================= Autonomous Mode (Runs) =========================
    _run_tasks: dict = {}   # run_id -> asyncio.Task (for cancellation)

    def _sse_parse(chunk: bytes):
        """(event, obj) for one SSE chunk; ('', None) when there's no JSON body."""
        try:
            text = chunk.decode("utf-8", "replace")
        except Exception:
            return "", None
        event, data = "", ""
        for line in text.splitlines():
            if line.startswith("event: "):
                event = line[7:].strip()
            elif line.startswith("data: "):
                data = line[6:].strip()
        if not data or data == "[DONE]":
            return event, None
        try:
            return event, json.loads(data)
        except Exception:
            return event, None

    async def _drain_turn(session, on_wait=None, on_event=None, agen=None):
        """Drain one agentic turn headless with an idle-watchdog: a turn is only
        frozen if it emits nothing for its whole budget (tolerates slow-but-working
        generation). Returns the engine error message if the turn errored (the
        headless drain would otherwise DISCARD it and mis-read the turn as 'no
        progress'); else None. aclose swallows BaseException so its cleanup can't
        clobber the outcome; the call site converts a leaked CancelledError ->
        frozen. `on_wait(waited, kind)` fires every TICK_SECS while waiting so the
        UI can show the run is alive instead of a blank screen.

        `agen` overrides the SSE stream — tests drive the cancellation contract
        with a scripted generator instead of a real engine (AUDIT 03-4)."""
        if agen is None:
            agen = _llm_turn(session)
        err = None
        # The inner __anext__ task currently in flight. Held so an EXTERNAL
        # cancellation can cancel it too (AUDIT 03-4): cancelling only this
        # coroutine orphaned the generator, which kept reading the engine and
        # wrote a partial message after the run was already "stopped".
        task = None
        # The generous PREFILL budget covers the slow gaps: the first token of a
        # turn, a tool that takes a while to run, and the continuation request
        # that prefills a big context after a tool. A normal token->token gap
        # uses the tight IDLE budget. Being liberal here only ever prevents a
        # FALSE freeze; under-budgeting is what kills a working run.
        expect_prefill = True
        try:
            while True:
                budget = PREFILL_SECS if expect_prefill else IDLE_SECS
                kind = "starting" if expect_prefill else "generating"
                # Poll ONE long-lived __anext__ task on a tick. Never re-issue
                # wait_for per tick: cancelling __anext__ mid-await corrupts the
                # async generator (and leaks CancelledError). Only the final
                # timeout cancels it.
                task = asyncio.ensure_future(agen.__anext__())
                waited = 0.0
                while True:
                    # never let a tick overshoot the remaining budget, or a short
                    # budget would be rounded UP to a whole tick
                    slice_t = min(TICK_SECS, max(0.0, budget - waited))
                    done, _pending = await asyncio.wait({task}, timeout=slice_t)
                    if done:
                        break
                    waited += slice_t
                    if waited >= budget:
                        task.cancel()
                        raise FrozenTurnError()
                    if on_wait is not None:
                        try:
                            on_wait(waited, kind)
                        except Exception:
                            pass          # telemetry must never kill a turn
                try:
                    chunk = task.result()
                except StopAsyncIteration:
                    return err
                if on_wait is not None and waited:
                    try:
                        on_wait(0.0, kind)        # moving again — clear the notice
                    except Exception:
                        pass
                if on_event is not None:
                    ev, obj = _sse_parse(chunk)
                    if obj is not None:
                        try:
                            on_event(ev, obj)
                        except Exception:
                            pass          # telemetry must never kill a turn
                # a tool event => a tool is running and/or a continuation is about
                # to prefill; grant the next wait the generous budget.
                # AUDIT F12: docs/audit-2026-09-04-full.md — `housekeeping` is
                # the same promise made by end-of-turn work (compaction folds a
                # chunk at a time, each floored at COMPACT_MIN_TIMEOUT=120s).
                # Policing that at IDLE_SECS killed exactly the runs that had
                # grown big enough to need it, and reported the engine as
                # frozen.
                expect_prefill = (
                    any(e in chunk for e in PREFILL_EVENTS)
                    or (expect_prefill
                        and any(e in chunk for e in CONTROL_EVENTS)))
                if err is None and b"event: error" in chunk:
                    try:
                        payload = chunk.decode("utf-8", "replace").split(
                            "data:", 1)[1].strip()
                        err = str(json.loads(payload).get("message", ""))[:300]
                    except Exception:
                        err = "engine error"
        finally:
            # AUDIT 03-4: an external cancellation (stop_run cancelling the
            # driver task) only cancels THIS coroutine at the `asyncio.wait`
            # above; the inner `agen.__anext__()` task was orphaned, so the
            # generator stayed alive, kept reading the engine's SSE response and
            # persisted a partial message after the run said "stopped". Cancel
            # it and let it unwind BEFORE aclose — aclose on a still-running
            # generator raises RuntimeError, which the bare except swallowed, so
            # the response was never closed. Mirrors the watchdog path, which
            # already cancels the task before raising FrozenTurnError.
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass
            try:
                await agen.aclose()
            except BaseException:
                pass

    async def _compile_spec(run_id, sid):
        """Compile the mission INSIDE the run. Doing this in start_run made the
        Start button hang for the length of an engine call."""
        from . import runs as _runs
        run = _runs.load(run_id)
        if run is None or run.get("spec") is not None:
            return
        raw = run.get("mission", "")
        _runs.append_progress(run_id, "compiling your request into a plan",
                              "then working through it",
                              run.get("workspace", ""))

        async def _post(payload):
            r = await client.post("/v1/chat/completions",
                                  json={**payload, "id_slot": AUX_SLOT},
                                  timeout=180.0)
            r.raise_for_status()
            return r.json()

        spec = await _mission_mod.compile_mission(raw, _post)
        run = _runs.load(run_id) or run
        run["spec"] = spec
        if spec.get("compiled"):
            # the model now EXECUTES a plan instead of inventing one
            for st_ in spec["steps"]:
                _runs.plan_add(run_id, st_["description"])
            s0 = sessions.load(sid)
            if s0 is not None:
                s0["mission"] = _mission_mod.spec_block(spec, raw)
                sessions.save(s0)
        # R3-RUN-1: the fallback spec is NOT seeded into the plan.
        #
        # It is one synthetic step with `verification: none` and no artifact, so
        # seeding it would add a step that `verify_step` can never fail and that
        # `manage_plan` would then number AROUND — every `add` would land on #2
        # and the model's own "step #1" references would point at the wrong
        # thing. It was the empty plan, not the missing step, that made the
        # completion gate vacuous, and that is closed directly by the evidence
        # gate in the completion path (see `evidence` below).
        _runs.append_progress(
            run_id,
            f"plan ready — {len(spec['steps'])} step(s)"
            + ("" if spec.get("compiled") else " (compile failed; using the "
               "request as a single step)"),
            "starting step 1", run.get("workspace", ""))
        _save_run_merged(run)

    def _memory_store():
        from . import memory as _mem
        # A11d: `store_for`, not a fresh `MemoryStore`, so two restores in this
        # process share the store's RLock and the whole snapshot -> apply ->
        # rollback region is serialised even when the cross-process file lock
        # cannot be taken.
        return _mem.store_for(runtime.rigma_home() / "memory" / "memories.jsonl")

    def _score_current_step(run, delta):
        """Discredit/credit memories injected into the run's current step."""
        try:
            if os.environ.get("RIGMA_MEMORY") == "0":
                return
            from . import memory as _mem
            from . import runs as _runs
            pend = _runs.pending_tasks(run["id"])
            ids = (run.get("step_injected") or {}).get(
                str(pend[0]["id"]) if pend else "")
            if ids:
                _mem.score_memories(_memory_store(), ids, delta,
                                    run_id=run["id"])
        except Exception:
            _log.exception("memory: step scoring failed")

    async def _harvest_memories(run_id):
        """Distil this run's failures into rules. Post-mortem only."""
        from . import memory as _mem
        from . import runs as _runs
        if os.environ.get("RIGMA_MEMORY") == "0":
            return []
        actions = _runs.read_actions(run_id)
        if not actions:
            return []
        # the distiller is one small completion per event, capped at 3 — a few
        # seconds total at 36 tok/s, after the run has already finished. With
        # thinking left on, a template spent all 120 tokens reasoning.
        return await _mem.harvest_run(actions, _memory_store(), _aux_complete,
                                      run_id=run_id)

    async def _aux_complete(prompt: str, max_tokens: int = 120) -> str:
        """One small fresh-context completion on the aux slot, thinking off.
        Returns "" on any failure — aux calls are never load-bearing."""
        activity["last"] = _now()   # AUDIT F14: the engine is doing this work
        try:
            resp = await client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": prompt}],
                      "stream": False, "temperature": 0.2,
                      "max_tokens": max_tokens, "id_slot": AUX_SLOT,
                      "chat_template_kwargs": {"enable_thinking": False}},
                timeout=120.0)
            if resp.status_code != 200:
                return ""
            return resp.json()["choices"][0]["message"]["content"] or ""
        except Exception:
            return ""

    async def _content_judge(step: dict, run: dict) -> tuple[bool, str]:
        """Acceptance check for a content_check step: a separate LLM call in a
        FRESH context (same pattern as the memory conflict gate — the run's
        own context never judges its own work). Ambiguity resolves to PASS:
        a flaky judge must never brick a run."""
        text = (await _aux_complete(
            _mission_mod.content_judge_prompt(step, run.get("workspace", "")),
            max_tokens=60)).strip()
        head = text.split(None, 1)
        verdict = (head[0] if head else "").upper().strip(".:,!")
        if verdict == "FAIL":
            why = head[1].strip() if len(head) > 1 else ""
            return False, (why[:200] or "failed its acceptance check")
        return True, ""

    async def _reflect(run: dict) -> str:
        """In-run reflection (Reflexion, adapted for a weak model): when the
        run is demonstrably circling but still alive, a fresh-context advisor
        reads a DISTILLED action summary — never the raw transcript, per the
        anchoring guard — and returns a two-line diagnosis that is injected
        through the steer queue, the register the model actually obeys."""
        from . import runs as _runs
        rows = _runs.read_actions(run["id"])[-6:]
        if not rows:
            return ""
        lines = [f"{r.get('tool', '?')}({str(r.get('args', ''))[:80]}) -> "
                 f"{'ok' if r.get('ok') else 'ERROR'}" for r in rows]
        pend = _runs.pending_tasks(run["id"])
        step_txt = pend[0]["text"] if pend else "(no pending step)"
        text = (await _aux_complete(
            "You are a debugging advisor for an autonomous agent that is "
            "going in circles.\nIts current step: " + step_txt + "\n"
            "Its recent actions (newest last):\n" + "\n".join(lines) + "\n\n"
            "Reply with exactly two lines:\n"
            "DIAGNOSIS: <one sentence — what is going wrong>\n"
            "NEXT: <one concrete different action to try>")).strip()
        if "DIAGNOSIS" not in text.upper():
            return ""
        return "ADVISOR: " + text[:400]

    async def _save_guarded(session: dict, tries: int = 3) -> dict:
        """Save a whole session row against the revision it was loaded at.

        R3-2: the run loop's post-turn section takes ONE load and then writes
        it back from several places; every one of those writes is a whole-row
        replace, so an unguarded one erases whatever a second writer landed
        between the load and the write. On a lost race the row is reloaded and
        the SAME mutation is re-applied to the fresh row (the caller mutates
        before calling). Returns the row now in the store — the fresh one after
        a retry — so the caller's later reads see what actually persisted.
        A row that vanished (deleted mid-turn) is returned as-is; nothing here
        resurrects a chat the user removed.
        """
        for _ in range(tries):
            try:
                await asyncio.to_thread(sessions.save, session,
                                        base_rev=session[sessions.REV_KEY])
                return session
            except sessions.StaleWriteError:
                fresh = await asyncio.to_thread(sessions.load, session["id"])
                if fresh is None:
                    return session
                # carry this writer's change onto the row that won
                for k, v in session.items():
                    if k not in ("messages", sessions.REV_KEY):
                        fresh.setdefault(k, v)
                session = fresh
        return session

    async def _append_guarded(session: dict, entry: dict,
                              tries: int = 3) -> dict:
        """`_save_guarded` for the one case that is an append: the entry goes on
        the FRESH row after a reload, so a retry never duplicates it."""
        for _ in range(tries):
            session["messages"].append(entry)
            try:
                await asyncio.to_thread(sessions.save, session,
                                        base_rev=session[sessions.REV_KEY])
                return session
            except sessions.StaleWriteError:
                fresh = await asyncio.to_thread(sessions.load, session["id"])
                if fresh is None:
                    return session
                session = fresh
        return session

    async def _run_loop(run_id):
        import time as _time

        from . import tools as toolkit

        from . import runs as _runs
        # A18: the FIRST load gets the same guard as every later one. It used to
        # be a bare `_runs.load(run_id)` followed by `run["session_id"]`, and
        # `load` swallows every exception and returns None — so one transient
        # unreadable run.json raised TypeError HERE, the driver task died before
        # its first iteration, and the run stayed `running` with its slot
        # claimed: pause and inject answered 409 "run has no driver", restart
        # 409 "run is running", a new run 409 "a run is already active". Only
        # Stop cleared it. Found by the full suite under concurrency
        # (test_phase4_lifecycle's restart test), not by reading.
        #
        # DR8: the first load lives INSIDE the try/finally. Its `return` used to
        # sit BEFORE it, so a run released here skipped every piece of
        # end-of-run cleanup: the chat kept `mission`/`run_id` (so it was never
        # auto-titled again and compacted in masking style), no "RUN
        # INTERRUPTED" line reached progress.md, and the dead driver task stayed
        # in `_run_tasks`. `sid` starts empty and is only filled once a record
        # was actually recovered, so the cleanup never touches a chat it cannot
        # prove belongs to this run.
        prev_sig = None
        sid = ""
        try:
            run, readable = _load_run_for_loop(_runs, run_id)
            if not readable:
                # `_release_unreadable_run` returns the record it managed to
                # recover, so the finally below can still clear THIS run's
                # session when the file turned out to be readable after all.
                released = _release_unreadable_run(
                    _runs, run_id, "run state could not be read")
                if released:
                    sid = str(released.get("session_id") or "")
                return
            if run is None:
                return                # deleted: nothing to drive
            sid = run["session_id"]
            try:
                await _compile_spec(run_id, sid)
            except Exception:
                pass                  # never block a run on compilation
            while True:
                # R3-RUN-5: `_runs.load` swallows EVERY exception and returns
                # None, so "I could not read my own state" was indistinguishable
                # from "the run was deleted" — and the loop simply broke. run.json
                # then stayed `running` with active.json still pointing at it and
                # no driver: pause and inject answered 409 "run has no driver",
                # restart answered 409 "run is running", and a new run answered
                # 409 "a run is already active". Only the Stop button could clear
                # it. Retried first, because the failure is a transient lock far
                # more often than a deletion; if it still cannot be read, the slot
                # is RELEASED with a terminal status instead of being left claimed
                # by a loop that no longer exists.
                run, readable = _load_run_for_loop(_runs, run_id)
                if not readable:
                    # A18: `run` is None here by construction, so the old
                    # `if run is not None: set_status(...)` was dead code and
                    # the slot stayed claimed. Release it explicitly.
                    _release_unreadable_run(_runs, run_id,
                                            "run state could not be read")
                    break
                if run is None:
                    break
                if run.get("paused"):
                    # BANK the paused interval. The pause short-circuited BEFORE
                    # `budget_exceeded`, so the clock kept running while nothing
                    # happened: an 8-hour run started at 23:00, paused at 23:20
                    # by ask_user, was still holding the run slot at 08:00 with
                    # nothing done — and answering it resumed straight into
                    # budget_exhausted, discarding the answer (AUDIT F44).
                    held_since = run.get("_paused_at") or 0
                    if not held_since:
                        run["_paused_at"] = held_since = _time.time()
                        _save_run_merged(run)
                    # A MODEL-initiated pause is the run asking a question, not
                    # the owner choosing to stop, and it otherwise holds the one
                    # run slot forever: `active.json` still points here, so every
                    # subsequent POST /api/runs is refused with 409.
                    if (run.get("status") not in _runs.TERMINAL
                            and run.get("pending_question")
                            and _time.time() - held_since > PAUSE_MAX_SECS):
                        _runs.set_status(
                            run, "stalled",
                            f"paused waiting for an answer for over "
                            f"{PAUSE_MAX_SECS // 60} minutes — answer it and "
                            f"restart the run")
                        break
                    await asyncio.sleep(3)
                    continue
                if run.get("_paused_at"):
                    # resume: hand back exactly the time the pause cost
                    run["deadline"] = (run.get("deadline", 0)
                                       + max(0.0, _time.time()
                                             - float(run["_paused_at"])))
                    run["_paused_at"] = 0
                    _save_run_merged(run)
                if run.get("status") != "running":
                    break
                over = _runs.budget_exceeded(run)
                if over:
                    _runs.set_status(run, "budget_exhausted", over)
                    break
                if run.get("error_streak", 0) >= K_ERROR:
                    # a memory injected into the step that just failed gets
                    # discredited fast: -2 against +1, asymmetric on purpose
                    _score_current_step(run, -2)
                    _runs.set_status(run, "stalled", "too many tool errors")
                    break
                if run.get("lazy_streak", 0) >= K_LAZY:
                    if not run.get("completion_checked"):
                        # The model may have FINISHED the work but forgotten to
                        # call task_complete (common — it just goes quiet). Before
                        # giving up, issue ONE explicit ultimatum to finish cleanly
                        # (or take the next step). Only stall if it idles again.
                        run["completion_checked"] = True
                        run["force_completion"] = True
                        run["lazy_streak"] = 0
                        _save_run_merged(run)
                    else:
                        _score_current_step(run, -2)
                        _runs.set_status(run, "stalled", "no progress / idle")
                        break
                # In-run reflection: at HALF the error budget, or the second
                # lazy strike — the moments the run is demonstrably circling
                # but still alive. All learning used to be post-mortem; a
                # struggling run could not rescue itself.
                try:
                    want_err = (run.get("error_streak", 0) >= K_ERROR // 2
                                and not run.get("_reflected_err"))
                    want_lazy = (run.get("lazy_streak", 0) >= 2
                                 and not run.get("_reflected_lazy"))
                    if want_err or want_lazy:
                        run["_reflected_err" if want_err
                            else "_reflected_lazy"] = True
                        advice = await _reflect(run)
                        if advice:
                            run.setdefault("steer_queue", []).append(advice)
                            pend_r = _runs.pending_tasks(run_id)
                            run["_last_reflection"] = {
                                "text": advice,
                                "step": pend_r[0]["id"] if pend_r else None}
                            # give the advice a fair number of turns
                            run["error_streak"] = min(
                                run.get("error_streak", 0), K_ERROR // 4)
                            _runs.append_progress(
                                run_id, "advisor: " + advice[:120],
                                "apply the advice", run.get("workspace", ""))
                        _save_run_merged(run)
                except Exception:
                    _log.exception("reflection failed")
                session = await asyncio.to_thread(sessions.load, sid)
                if session is None:
                    _runs.set_status(run, "error", "session was deleted")
                    break
                driving = _driving_message(run, session)
                # Per-step memory recall: ONCE when the step changes, never per
                # turn (per-turn injection is what caused the narration loop).
                # Hard metadata filter + hybrid BM25/dense; passive note lines,
                # same register as RUN STATE. Injected ids are remembered so
                # step outcomes can score them (+1 done / -2 stalled).
                try:
                    if os.environ.get("RIGMA_MEMORY") != "0":
                        pend = _runs.pending_tasks(run_id)
                        cur_step = str(pend[0]["id"]) if pend else ""
                        if cur_step and cur_step != run.get("_mem_step"):
                            # 14-10: the embedding inference runs in a worker
                            hits = await _recall_memories(
                                _memory_store().all(), pend[0].get("text", ""),
                                run.get("workspace", ""))
                            run["_mem_step"] = cur_step
                            if hits:
                                driving += ("\n### NOTES (from earlier runs)\n"
                                            + "\n".join("  • " + h.get("text", "")
                                                        for h in hits))
                                inj = run.setdefault("step_injected", {})
                                inj[cur_step] = [h.get("id") for h in hits]
                                _runs.append_progress(
                                    run_id, f"recalled {len(hits)} memories "
                                    f"for step #{cur_step}",
                                    pend[0].get("text", "")[:60],
                                    run.get("workspace", ""))
                            _save_run_merged(run)
                except Exception:
                    _log.exception("memory: per-step recall failed")
                # AUDIT 03-5: save with base_rev. This whole-row write used to
                # be unconditional, so a message that landed in the session
                # while the driving line was being built (a rename, another
                # writer) was silently dropped by it. On a stale write, reload
                # and re-append: the driving line is the run's own turn input.
                for _try in range(3):
                    session["messages"].append({"role": "user",
                                                "content": driving})
                    try:
                        await asyncio.to_thread(
                            sessions.save, session,
                            base_rev=session[sessions.REV_KEY])
                        break
                    except sessions.StaleWriteError:
                        fresh = await asyncio.to_thread(sessions.load, sid)
                        if fresh is None:
                            break
                        session = fresh
                frozen = False
                turn_err = None

                def _tick(waited, kind, _rid=run_id):
                    # publish "still alive, N seconds in" so a slow turn shows
                    # movement in the UI instead of a blank progress panel.
                    # live.json, NOT run.json — this fires every few seconds.
                    lv = _runs.load_live(_rid)
                    lv["waiting_secs"] = int(waited)
                    lv["waiting_kind"] = kind
                    _runs.save_live(_rid, lv)

                # Live activity feed: thinking, tool calls and results as they
                # happen. Without this the UI shows "(waiting…)" for minutes and
                # a working run is indistinguishable from a dead one.
                # seed from what's already there so the feed is a ROLLING history
                # across turns, not just the current turn (a per-turn feed shows
                # one line and looks broken)
                live = {"items": list(_runs.load_live(run_id).get("activity") or []),
                        "last": 0.0}

                def _flush_live(_rid=run_id):
                    lv = _runs.load_live(_rid)
                    lv["activity"] = live["items"][-LIVE_MAX:]
                    _runs.save_live(_rid, lv)
                    live["last"] = _time.time()

                def _activity(ev, obj):
                    kind = text = None
                    if ev == "tool_result":
                        kind = "result"
                        raw = str(obj.get("result", ""))
                        # mark the cut: a bare slice ends mid-path and reads as
                        # corrupted data (the model got the FULL result)
                        text = (raw[:LIVE_RESULT_MAX] + " …(display clipped — the model sees the full text)"
                                if len(raw) > LIVE_RESULT_MAX else raw)
                    elif ev == "tool":
                        a = obj.get("args") or {}
                        arg = ", ".join(f"{k}={str(v)[:48]}"
                                        for k, v in list(a.items())[:3])
                        kind = "tool"
                        text = f"{obj.get('name', '?')}({arg})"
                    elif ev == "think":
                        kind, text = "think", str(obj.get("delta", ""))
                    elif not ev and "delta" in obj:
                        kind, text = "say", str(obj.get("delta", ""))
                    if not kind or not text:
                        return
                    items = live["items"]
                    # coalesce streamed text; tool calls stay discrete milestones
                    if kind in ("think", "say") and items and items[-1]["kind"] == kind:
                        merged = items[-1]["text"] + text
                        if len(merged) > LIVE_TEXT_MAX:
                            # keep the TAIL (what it's doing now), but say so —
                            # a bare slice starts mid-word and reads as garbage
                            merged = "…" + merged[-LIVE_TEXT_MAX:]
                        items[-1]["text"] = merged
                    else:
                        items.append({"kind": kind, "text": text})
                    del items[:-LIVE_MAX]
                    # flush milestones instantly; throttle token streams
                    if kind in ("tool", "result") or _time.time() - live["last"] > 1.5:
                        _flush_live()

                # AUDIT 03-2: how many messages the session held before this
                # turn, so the turn's engine usage can be charged exactly once.
                _msg_n = len(session.get("messages") or [])
                try:
                    turn_err = await _drain_turn(session, on_wait=_tick,
                                                 on_event=_activity)
                except FrozenTurnError:
                    frozen = True
                except asyncio.CancelledError:
                    # /stop sets status BEFORE cancelling, so a cancel with the
                    # run still "running" is the idle-timeout's leaked inner
                    # cancellation — treat it as a frozen turn, not a stop
                    if (_runs.load(run_id) or {}).get("status") == "running":
                        frozen = True
                    else:
                        raise
                except Exception as e:
                    _runs.set_status(_runs.load(run_id) or run, "error",
                                     f"turn failed: {str(e)[:200]}")
                    break
                if live["items"]:
                    _flush_live()                # persist the tail of this turn
                run = _runs.load(run_id) or run
                # AUDIT 03-2: charge this turn's engine usage to the run, or
                # `token_cap`/`tokens_used` are dead fields and the token
                # clause of budget_exceeded can never bind. The engine's
                # usage/timings are recorded on the assistant message's
                # `stats` (prompt_tokens + tokens); sum only the messages THIS
                # turn added, so a turn that persisted nothing is not charged
                # again for the previous turn's message.
                try:
                    _added = 0
                    for _m in (session.get("messages") or [])[_msg_n:]:
                        if _m.get("role") != "assistant":
                            continue
                        _stt = _m.get("stats") or {}
                        _added += int(_stt.get("prompt_tokens") or 0)
                        _added += int(_stt.get("tokens") or 0)
                    if _added:
                        run["tokens_used"] = (int(run.get("tokens_used", 0))
                                              + _added)
                except Exception:
                    pass          # accounting must never kill a run
                _lv = _runs.load_live(run_id)
                _lv["waiting_secs"] = 0          # turn is over; clear the notice
                _runs.save_live(run_id, _lv)
                if frozen:
                    run["frozen_streak"] = run.get("frozen_streak", 0) + 1
                    _runs.append_progress(run_id, "(a turn froze — no output)",
                                          "retry", run.get("workspace", ""))
                    try:
                        await _ensure_loaded()   # best-effort engine restart
                    except Exception:
                        pass
                    if run["frozen_streak"] >= M_FROZEN:
                        _runs.set_status(run, "frozen", "engine unresponsive")
                        break
                    run["iteration"] = run.get("iteration", 0) + 1
                    _save_run_merged(run)
                    continue
                run["frozen_streak"] = 0
                if turn_err:      # the engine rejected/failed the turn — SURFACE it
                    _runs.append_action(run_id, "(engine)", turn_err, False)
                    low = turn_err.lower()
                    if "parser" in low or "template" in low:
                        # FATAL and unrecoverable within a run: the engine can't
                        # build a tool-call parser for this request, so every
                        # turn 400s identically — fail fast instead of burning
                        # the retry budget. Point at the log, not the model:
                        # the usual cause is a request the template rejects
                        # (e.g. a strict template that forbids >1 system block).
                        _runs.append_progress(
                            run_id, "FATAL ENGINE ERROR: " + turn_err,
                            "the engine rejected the chat template while building "
                            "the tool-call parser — see the llama-server log; if "
                            "this persists, try a model with a standard template",
                            run.get("workspace", ""))
                        _runs.set_status(run, "error", "engine could not build a "
                                         "tool-call parser for this template")
                        break
                    # AUDIT F14: docs/audit-2026-09-04-full.md — a
                    # connection-shaped error means the engine is GONE (idle
                    # auto-unload, a crash, a manual unload). Only the frozen
                    # branch reloaded it, so a run that hit this instead
                    # retried against a dead port eight times and ended
                    # "stalled" with no reload ever attempted.
                    if any(w in low for w in ("unreachable", "unloaded",
                                              "connect", "refused")):
                        try:
                            await _ensure_loaded()
                        except Exception:
                            pass
                    run["error_streak"] = run.get("error_streak", 0) + 1
                    _runs.append_progress(run_id, "ENGINE ERROR: " + turn_err,
                                          "retrying", run.get("workspace", ""))
                    run["iteration"] = run.get("iteration", 0) + 1
                    prev_sig = None
                    _save_run_merged(run)
                    continue
                # 14-5: ONE load for the whole post-turn section. It used to hit
                # sqlite at four more places (the trace read, the tool-result
                # append, the no-network flip and the two prose probes) with the
                # same session — ~28 ms each on an image-bearing chat, on the
                # loop.
                session = await asyncio.to_thread(sessions.load, sid)
                trace = _last_trace(session)
                for t in trace:
                    _runs.append_action(
                        run_id, t.get("name"), t.get("args"),
                        call_ok(t))
                    _runs.log_tool_action(run_id, t.get("name"), t.get("args"),
                                          str(t.get("result", "")),
                                          run.get("workspace", ""))
                # Carry the RESULT forward. build_messages() sanitises messages
                # to role/content, so tool_trace (where results live) never
                # re-enters context — across turns the model cannot see what any
                # tool returned, only its own narration. That is the real cause
                # of the re-orientation loop: it re-lists folders and re-reads
                # files to rediscover findings it already made.
                # user role, deliberately: a 2nd system message 400s this chat
                # template, and role:"tool" needs a matching tool_call_id.
                if trace:
                    s4 = session
                    if s4 is not None:
                        # generous cap: in one-action mode the turn ends right
                        # after the call, so THIS is the only copy the model
                        # ever sees. Truncating hard here silently turns
                        # read_file into "read the first 1200 bytes". Tools
                        # already cap their own output; compaction reclaims it.
                        entry = {
                            "role": "user",
                            # tagged so observation masking can find these
                            # structurally instead of sniffing the text prefix.
                            # build_messages() strips both keys, so neither
                            # ever reaches the model.
                            "kind": "tool_result",
                            "tools": [{"name": t.get("name"),
                                       "ok": call_ok(t)} for t in trace],
                            "content": "\n".join(
                                f"TOOL RESULT {t.get('name')}: "
                                + _clip(str(t.get("result", "")), RESULT_MAX)
                                for t in trace)}
                        # R3-2: GUARDED, the way the driving-line write above is
                        # (AUDIT 03-5). This whole-row save used to go out with
                        # no base_rev against the snapshot taken at "ONE load
                        # for the whole post-turn section" — and there are two
                        # awaits between that load and here (the two
                        # append_action/log_tool_action calls), so a rename, a
                        # PATCH, or any other writer that landed in the window
                        # was silently erased by this write. On a stale write,
                        # reload and re-append: the tool result is this turn's
                        # own work and the other writer's message is not ours
                        # to drop.
                        s4 = await _append_guarded(s4, entry)
                        session = s4
                ext = sum(1 for t in trace if t.get("name") in _EXTERNAL_TOOLS)
                run["external_calls"] = run.get("external_calls", 0) + ext
                if (run["external_calls"] >= MAX_EXTERNAL
                        and (session or {}).get("run_profile") != "no-network"):
                    s3 = session
                    if s3:
                        # R3-2: same guard as the tool-result write above — this
                        # is a whole-row save off the post-turn snapshot, and
                        # awaits have happened since it was taken.
                        s3["run_profile"] = "no-network"
                        s3 = await _save_guarded(s3)
                        session = s3
                    _runs.append_progress(run_id, "external-API budget reached — "
                                          "network tools disabled", "continue "
                                          "offline", run.get("workspace", ""))
                if any(t.get("name") == "task_complete" for t in trace):
                    # Evidence beats self-report. If plan steps are still open,
                    # refuse the claim and name the step — a weak model will
                    # declare victory with work outstanding. Capped so a
                    # mis-built plan can't make the run unfinishable.
                    pending = _runs.pending_tasks(run_id)
                    # ...and check the compiled spec's artifacts ON DISK. A step
                    # the model ticked off whose file never appeared is not done,
                    # whatever it says.
                    missing = []
                    for st_ in (run.get("spec") or {}).get("steps", []):
                        ok_, why = _mission_mod.verify_step(
                            st_, run.get("workspace", ""))
                        if not ok_:
                            missing.append(f"#{st_['id']}: {why}")
                    challenges = run.get("completion_challenges", 0)
                    verified_once = bool(run.get("verified_once"))
                    # R3-RUN-2. This used to accept the completion as soon as
                    # `challenges` hit the cap, WHATEVER was still outstanding:
                    # `if missing and challenges < MAX: refuse` / `if pending and
                    # challenges < MAX: refuse` / `if not verified_once: ...` /
                    # then straight to "done". So a run whose steps were all still
                    # PENDING was written done with the model's unverified claim
                    # as its summary, and the summary listed only BLOCKED steps —
                    # the pending ones were invisible. Measured: four
                    # `task_complete` calls on a two-step plan produced
                    # `STATUS done | CHALLENGES 2 | PLAN [{pending}, {pending}]`
                    # with zero files written.
                    #
                    # The cap exists so a mis-built plan cannot make a run
                    # unfinishable, and that is still honoured — but it now ends
                    # the run HONESTLY. `stalled` with the work named beats `done`
                    # with a claim nobody checked, and the UI renders the
                    # difference.
                    if (missing or pending) and challenges < MAX_COMPLETION_CHALLENGES:
                        run["completion_challenges"] = challenges + 1
                        run["iteration"] = run.get("iteration", 0) + 1
                        bits = []
                        if missing:
                            run["_missing_artifacts"] = missing[:4]
                            bits.append("; ".join(missing[:3]))
                        if pending:
                            run["_challenge_pending"] = True
                            bits.append(f"{len(pending)} step(s) still pending — "
                                        f"finish #{pending[0]['id']} "
                                        f"{pending[0]['text']}")
                        _runs.append_progress(
                            run_id, "task_complete refused — work outstanding",
                            " / ".join(bits), run.get("workspace", ""))
                        _save_run_merged(run)
                        prev_sig = None
                        continue
                    if not verified_once:
                        # One free extra turn to gather evidence, and only if the
                        # challenge budget above did not already spend it.
                        run.update(verified_once=True, _verify_pending=True,
                                   error_streak=0, lazy_streak=0)
                        run["iteration"] = run.get("iteration", 0) + 1
                        _save_run_merged(run)
                        prev_sig = None
                        continue
                    if missing or pending:
                        # The budget is spent and work is still outstanding. End
                        # honestly rather than reporting success.
                        run["summary"] = (
                            "STOPPED SHORT — the run claimed completion with work "
                            "outstanding, and the challenge budget is spent.\n"
                            + ("Missing deliverables: " + "; ".join(missing)
                               + "\n" if missing else "")
                            + ("Still pending: "
                               + "; ".join(f"#{t['id']} {t['text']}"
                                           for t in pending)
                               + "\n" if pending else "")
                            + "Nothing below was verified as complete.")
                        _runs.append_progress(
                            run_id, "task_complete rejected — work still "
                            "outstanding after the challenge budget",
                            run["summary"][:300], run.get("workspace", ""))
                        _runs.set_status(run, "stalled", "deliverables missing")
                        break
                    # R3-RUN-1: EVIDENCE. A completion claim is only worth
                    # accepting if the run actually DID something.
                    #
                    # This is the gate that closes the reported hole. When the
                    # mission compiler falls back (`parse_spec` returns None for
                    # any reply that is not a valid spec object — a documented,
                    # deliberate path) the plan is EMPTY, so `pending` is empty,
                    # and the fallback step's verification is `type: none` with no
                    # artifact, so `missing` is empty too. Both gates were
                    # therefore vacuous and the run reported "done — mission
                    # complete" after two `task_complete` calls with no file
                    # written and no verification tool ever run — the UI rendering
                    # "finished" over nothing.
                    #
                    # Requiring one successful non-bookkeeping tool call is the
                    # smallest check that is true of real work and false of the
                    # reported case. It is deliberately measured over the WHOLE
                    # run, not this turn: a run that did its work earlier and is
                    # now tidying up must still be able to finish.
                    done_any = [t for t in trace
                                if t.get("name") not in _BOOKKEEPING_TOOLS
                                and call_ok(t)]
                    if not done_any and not (run.get("evidence_calls") or 0):
                        run["summary"] = (
                            "STOPPED SHORT — the run claimed the mission was "
                            "complete without doing any work: no tool that "
                            "changes anything ran, and no deliverable was "
                            "produced. The request could not be compiled into a "
                            "plan, so there was nothing to check against.")
                        _runs.append_progress(
                            run_id, "task_complete rejected — nothing was done",
                            run["summary"][:300], run.get("workspace", ""))
                        _runs.set_status(run, "stalled", "no work performed")
                        break
                    summ = next((t.get("args", {}).get("summary", "")
                                 for t in trace
                                 if t.get("name") == "task_complete"), "")
                    run["summary"] = str(summ)[:2000]
                    blocked = _runs.blocked_tasks(run_id)
                    if blocked:
                        # honesty over gloss: steps the run routed around are
                        # reported, never silently absorbed into "done"
                        run["summary"] = (run["summary"]
                                          + "\n\nBLOCKED (not completed): "
                                          + "; ".join(
                                              f"#{t['id']} {t['text']} — "
                                              f"{t.get('blocked_reason', '')}"
                                              for t in blocked))[:2400]
                    _runs.set_status(run, "done", "task_complete (verified)")
                    break
                run["_verify_pending"] = False
                # A turn that produced PROSE instead of a tool call is scored as
                # unproductive — but the prose may BE the work (the owner watched
                # it write ~60 prompts into a reply that was then discarded).
                # Save it, tell the model where it went, and let it carry on.
                if not trace:
                    # Did it TYPE a tool name instead of calling one? Name that
                    # mistake exactly — a generic "you produced nothing" nudge
                    # doesn't tell it what it got wrong.
                    tail_txt = ""
                    for m in reversed((session or {}).get("messages", [])):
                        if m.get("role") == "assistant":
                            tail_txt = str(m.get("content") or "").strip()
                            break
                    probe = re.sub(r"[^a-z_]", "", tail_txt.lower())[:40]
                    if probe and len(tail_txt) < 120:
                        hit = toolkit.resolve_tool_name(probe)
                        if hit:
                            run["_echoed_tool"] = hit
                if not trace:
                    said = ""
                    for m in reversed((session or {}).get("messages", [])):
                        if m.get("role") == "assistant":
                            said = str(m.get("content") or "")
                            break
                    if len(said.strip()) >= DRAFT_MIN_CHARS:
                        try:
                            from pathlib import Path as _P
                            ws = _P(run.get("workspace")
                                    or _P.home()) / "rigma-drafts"
                            ws.mkdir(parents=True, exist_ok=True)
                            dpath = ws / f"draft-{run.get('iteration', 0):03d}.md"
                            dpath.write_text(said, encoding="utf-8")
                            run["drafts"] = (run.get("drafts") or []) + [str(dpath)]
                            run["_draft_saved"] = str(dpath)
                            _runs.append_progress(
                                run_id, f"reply was prose, not a tool call — "
                                f"saved {len(said)} chars to {dpath.name}",
                                "tell it to write deliverables with write_file",
                                run.get("workspace", ""))
                        except Exception:
                            pass
                productive = [t for t in trace
                              if t.get("name") not in _BOOKKEEPING_TOOLS
                              and call_ok(t)]
                # R3-RUN-1: remember that real work happened, so a completion
                # claim made on a LATER turn is still backed by evidence from an
                # earlier one. Without this the gate below would only see the
                # current turn's calls and would refuse a run that had already
                # done its work and was now tidying up.
                if productive:
                    run["evidence_calls"] = ((run.get("evidence_calls") or 0)
                                             + len(productive))
                # ADVANCE THE PLAN OURSELVES. The model rarely calls
                # manage_plan(complete), so a finished step stays pending and the
                # driving line repeats "Do this now: #1 ..." forever — the owner
                # watched it re-sample the same images three turns running.
                # An artifact step completes when its file verifies; an
                # exploration step (nothing to verify) completes after one
                # productive action, because repeating it achieves nothing.
                if productive:
                    pend = _runs.pending_tasks(run_id)
                    if pend:
                        cur = pend[0]
                        spec_steps = (run.get("spec") or {}).get("steps") or []
                        st_spec = next((s for s in spec_steps
                                        if s.get("description") == cur.get("text")),
                                       None)
                        done_now, why = True, "no artifact to verify"
                        if st_spec and st_spec.get("artifact"):
                            done_now, why = _mission_mod.verify_step(
                                st_spec, run.get("workspace", ""))
                        if done_now and st_spec and str(
                                (st_spec.get("verification") or {})
                                .get("type", "")) == "content_check":
                            # existence passed; now the CONTENT is judged in a
                            # fresh context — "the server decides doneness"
                            # used to mean "the file is big enough"
                            ok_c, why_c = await _content_judge(st_spec, run)
                            if not ok_c:
                                done_now = False
                                fail = (f"step #{cur['id']}: "
                                        f"{st_spec.get('artifact', 'the file')}"
                                        f" exists but fails its check: {why_c}")
                                if run.get("_last_content_fail") != fail:
                                    run["_last_content_fail"] = fail
                                    run.setdefault("steer_queue", []).append(
                                        fail + " — fix the CONTENT of that "
                                        "file, then continue.")
                                _runs.append_progress(
                                    run_id, "content check failed", fail,
                                    run.get("workspace", ""))
                        if done_now:
                            # a completed step right after advisor advice on
                            # that same step = a technique worth keeping —
                            # populating the memory kind that existed in
                            # retrieval but was never written
                            lr = run.get("_last_reflection") or {}
                            if (str(lr.get("step")) == str(cur["id"])
                                    and lr.get("text")
                                    and os.environ.get("RIGMA_MEMORY") != "0"):
                                try:
                                    from . import memory as _mem2
                                    tech = str(lr["text"]).replace(
                                        "ADVISOR:", "").strip()
                                    asyncio.ensure_future(
                                        _mem2.add_consolidated(
                                            _memory_store(), "technique",
                                            "When stuck: " + tech[:280],
                                            _aux_complete, run_id=run_id))
                                except Exception:
                                    pass
                                run["_last_reflection"] = None
                            _runs.plan_complete(run_id, cur["id"])
                            _runs.append_progress(
                                run_id, f"step #{cur['id']} complete "
                                f"({cur['text'][:80]})",
                                _runs.next_pending(run_id) or "verify and finish",
                                run.get("workspace", ""))
                            # the step succeeded: credit the memories that were
                            # injected into it. This is the ONLY thing that ever
                            # retires a wrong rule — there is no time decay, and
                            # an unused memory is dropped by nothing but the cap
                            # (see memory.score_memories).
                            ids = (run.get("step_injected") or {}).get(
                                str(cur["id"]))
                            if ids and os.environ.get("RIGMA_MEMORY") != "0":
                                from . import memory as _mem
                                _mem.score_memories(_memory_store(), ids, +1,
                                                    run_id=run_id)
                sig = _turn_sig(trace)
                # Bookkeeping is not work. A turn that only ticks plan items and
                # logs "done: X" while producing NO artifact must NOT reset the
                # idle streak — otherwise the model narrates its way through the
                # whole plan ("Now I'll generate prompts 1-25...") without ever
                # writing anything, and the watchdog reads it as healthy.
                if not trace:
                    run["lazy_streak"] = run.get("lazy_streak", 0) + 1
                elif all(not call_ok(t) for t in trace):
                    run["error_streak"] = run.get("error_streak", 0) + 1
                elif not productive and run.get("iteration", 0) > 0:
                    # iteration 0 is legitimately plan-building, so exempt it
                    run["lazy_streak"] = run.get("lazy_streak", 0) + 1
                elif sig == prev_sig:
                    run["lazy_streak"] = run.get("lazy_streak", 0) + 1
                else:
                    run.update(error_streak=0, lazy_streak=0,
                               completion_checked=False,
                               _reflected_err=False, _reflected_lazy=False,
                               last_progress_at=_time.time())
                prev_sig = sig
                # PER-STEP attempt budget: N turns on the same pending step
                # without it completing -> mark it blocked and route around.
                # The streaks are global — one impossible step used to hold
                # the whole remaining plan hostage until 8 all-error turns
                # killed the run entirely.
                try:
                    pend_now = _runs.pending_tasks(run_id)
                    cur_id = pend_now[0]["id"] if pend_now else None
                    if cur_id is None or cur_id != run.get("_cur_step_id"):
                        run["_cur_step_id"], run["_step_turns"] = cur_id, 0
                    elif trace:
                        run["_step_turns"] = run.get("_step_turns", 0) + 1
                        if run["_step_turns"] >= K_STEP_ATTEMPTS:
                            last_err = next(
                                (str(t.get("result", ""))[:160]
                                 for t in reversed(trace)
                                 if not call_ok(t)),
                                "no verifiable progress")
                            _runs.plan_block(run_id, cur_id, last_err)
                            nxt = (_runs.next_pending(run_id)
                                   or "verify and finish")
                            _runs.append_progress(
                                run_id,
                                f"step #{cur_id} BLOCKED after "
                                f"{K_STEP_ATTEMPTS} attempts "
                                f"({last_err[:80]})",
                                nxt, run.get("workspace", ""))
                            run.setdefault("steer_queue", []).append(
                                f"Step #{cur_id} is now BLOCKED (attempted "
                                f"{K_STEP_ATTEMPTS} times: {last_err[:120]})."
                                f" SKIP it — do NOT retry it. Move on to: "
                                f"{nxt}. Blocked steps are reported honestly "
                                "at the end.")
                            # the block IS the graded response — don't let the
                            # global streak double-punish the same failure
                            run["error_streak"] = 0
                            run["_cur_step_id"], run["_step_turns"] = None, 0
                except Exception:
                    _log.exception("step-budget accounting failed")
                run["iteration"] = run.get("iteration", 0) + 1
                _save_run_merged(run)
        except asyncio.CancelledError:
            r = _runs.load(run_id)
            if r and r.get("status") == "running":
                _runs.set_status(r, "stopped", "cancelled")
            raise
        except Exception as e:
            r = _runs.load(run_id)
            if r:
                _runs.set_status(r, "error", f"loop crashed: {str(e)[:200]}")
        finally:
            _run_tasks.pop(run_id, None)
            # DR8: `sid` is empty when the first load never recovered a record
            # (an unreadable state that could not be re-read). There is then no
            # chat we can prove belongs to this run, so the session cleanup is
            # skipped rather than guessed at.
            s2 = sessions.load(sid) if sid else None
            if s2 is not None and s2.get("mission"):
                # R3-2: the LAST unguarded whole-row save in the run. The chat's
                # own UI is back on this session the moment the run ends (the
                # rail hides it only while the run is active), so a message that
                # landed between this load and this write — the owner typing the
                # instant the run stopped — was erased by it. Guarded, with one
                # retry: the fields this write owns are cleared on whatever row
                # won the race, and nothing else in the row is touched.
                for _try in range(3):
                    s2["mission"] = ""
                    s2["run_id"] = ""
                    try:
                        sessions.save(s2, base_rev=s2[sessions.REV_KEY])
                        break
                    except sessions.StaleWriteError:
                        fresh2 = sessions.load(sid)
                        if fresh2 is None:
                            break
                        s2 = fresh2
            r = _runs.load(run_id)
            if r:
                try:
                    _runs.append_progress(
                        run_id, f"RUN {r.get('status', '?').upper()}: "
                        + (r.get("summary") or r.get("halt_reason", "")),
                        "(run ended)", r.get("workspace", ""))
                except Exception:
                    pass
                # Post-mortem: mine the action trace for lessons. Runs AFTER
                # the run has already ended, so it cannot affect its outcome,
                # and stays non-fatal — memory is never load-bearing.
                #
                # SHIELDED, because this finally usually runs with a
                # cancellation in flight: stop_run() calls task.cancel(), so a
                # bare await here re-raises CancelledError at its first await
                # point — and CancelledError is a BaseException, which the old
                # `except Exception` did not catch. Net effect before this fix:
                # every user-stopped run skipped its harvest AND aborted the
                # rest of cleanup, precisely on the runs whose lessons matter
                # most. shield() lets the harvest finish detached; the progress
                # note is best-effort.
                try:
                    fut = asyncio.ensure_future(_harvest_memories(run_id))
                    written = await asyncio.shield(fut)
                    if written:
                        _runs.append_progress(
                            run_id, f"learned {len(written)} lesson(s) for "
                            "next time", "(run ended)", r.get("workspace", ""))
                except asyncio.CancelledError:
                    pass          # harvest continues detached on the live loop
                except Exception:
                    _log.exception("memory: post-run harvest failed")

    @app.post("/api/runs")
    async def start_run(body: dict):
        from . import runs as _runs
        s = st.server_running()
        if s is None or s.get("unloaded"):
            return JSONResponse({"error": "no model is loaded — load one first"},
                                status_code=409)
        if _runs.active() is not None:
            return JSONResponse({"error": "a run is already active — stop it first"},
                                status_code=409)
        mission = str((body or {}).get("mission", "")).strip()
        if not mission:
            return JSONResponse({"error": "mission is required"}, status_code=400)
        # AUDIT 01-5: validate BEFORE `sessions.create` below, so a bad budget
        # answers 400 instead of 500-ing and leaving an orphaned chat behind it.
        # `float(None)` is the realistic shape: a UI that serialises
        # `parseFloat("")` sends NaN as null.
        try:
            budget_hours = float((body or {}).get("budget_hours", 8))
        except (TypeError, ValueError):
            return JSONResponse(
                {"error": "budget_hours: must be a number"}, status_code=400)
        # R3-RUN-4: NaN and Infinity are valid JSON numbers to Python's parser
        # (the bare `NaN` literal), and both slipped past `<= 0`: `nan <= 0` is
        # False, and `max(0.1, min(nan, 48.0))` is 0.1 — so a hand-rolled client
        # asking for an unbounded budget silently got a SIX-MINUTE run. Infinity
        # became the 48 h cap, which is at least the direction asked for but is
        # still not a number anyone chose. `math.isfinite` is the check.
        if not math.isfinite(budget_hours):
            return JSONResponse(
                {"error": "budget_hours: must be a finite number"},
                status_code=400)
        if budget_hours <= 0:
            return JSONResponse(
                {"error": "budget_hours: must be greater than 0"},
                status_code=400)
        # A7: an unrecognised `profile` used to be silently coerced to "all" —
        # the profile that grants the full network and delete surface — at both
        # this route and `runs.create`, so a typo, or a client that sent
        # "read-only", started the MOST permissive run and was told nothing. The
        # default when the field is ABSENT is still "all" (the owner's OD-1
        # choice, unchanged); a value that is PRESENT must be one of
        # `runs.PROFILES`. The type is checked first: `[] in PROFILES` raises
        # TypeError, it does not answer False, so an unhashable value would be a
        # 500 rather than this 400. `runs.create` keeps its own coercion for the
        # callers that never pass through this route (a macro, an internal run);
        # here the 400 above makes any else-branch dead, so the value is passed
        # through unchanged (A7 nit 1).
        profile = (body or {}).get("profile", "all")
        if not isinstance(profile, str) or profile not in _runs.PROFILES:
            return JSONResponse(
                {"error": "profile: must be one of "
                          + ", ".join(sorted(_runs.PROFILES))},
                status_code=400)
        workspace = str((body or {}).get("workspace", "")).strip()
        # R3-4: an autonomous run could never be granted code execution, and no
        # surface could turn it on either. `allow_code=True` was set below while
        # `confirm_exec` stayed at its OFF default, so `run_shell`/`run_python`/
        # `start_job` were refused for EVERY run — and the refusal told the user to
        # enable a setting they could not reach, because an active run's chat is
        # filtered out of `/api/sessions` and the only grants UI is the open
        # chat's Sidecar. A run whose whole point is to act on the machine could
        # not run a single command.
        #
        # It stays an EXPLICIT, VALIDATED opt-in at creation time, defaulting to
        # OFF: 13-3 made execution require its own confirmation precisely because
        # the command blocklist is advisory, and silently turning it on for every
        # unattended run would undo that decision. `1` and `"true"` are refused
        # rather than coerced — `bool("false")` is True, which is the exact
        # stringly-typed grant 13-3 was written to stop.
        confirm_exec = (body or {}).get("confirm_exec", False)
        if not isinstance(confirm_exec, bool):
            return JSONResponse(
                {"error": "confirm_exec must be true or false"}, status_code=400)
        # Reasoning is ON by default: a long unattended job benefits from the
        # model planning each step. (The near-instant "0 tool calls" stall was
        # never thinking-in-circles — it was the engine 400ing on a bad chat
        # template; see _drain_turn.) Callers may override per run: effort
        # off | auto | on. Blank/absent -> "on".
        effort = (body or {}).get("effort", "on")
        if effort not in sessions.EFFORT_LEVELS:
            effort = "on"
        # Compile the prose into a systematic spec ONCE, here, instead of making
        # the model re-interpret a paragraph every turn (which is how batching
        # got ignored and phases got redone). Best-effort: a failed compile
        # falls back to a one-step spec so the run still starts.
        # NOTE: compilation happens in the RUN LOOP, not here. Awaiting a
        # 180s engine call before responding made the Start button look dead.
        sess = sessions.create(title="🤖 " + mission[:32])
        # What earlier runs learned, pinned into the system block so it is
        # stated ONCE and survives compaction. Set at run start and never
        # after, so it does not churn the cached prompt prefix. A model that
        # begins already knowing "you cannot retype long filenames" is a
        # different model; failing to read them just means it starts naive.
        #
        # The prompt is assembled for THIS engine's capabilities: a model with
        # no vision is not offered the vision tools, so it must not be told to
        # call them. The memory block is the last section, not a concatenation
        # glued on at the call site, so its position is a decision.
        _mem_block = ""
        try:
            if os.environ.get("RIGMA_MEMORY") != "0":
                from . import memory as _mem
                _mem_block = _mem.render_pitfall_block(_memory_store().all())
        except Exception:
            pass                   # memory is never load-bearing
        agent_prompt = _prompt.agent_prompt_with_memory(
            _mem_block, caps=_prompt_caps(registry, profile=profile))
        sess.update(use_tools=True, allow_code=True, auto_compact=True,
                    workspace=workspace,
                    mission=mission,       # replaced by the compiled spec
                    system_prompt=agent_prompt,          # agent role, not chat
                    effort=effort, one_action=True,
                    confirm_exec=confirm_exec,   # R3-4: explicit, default off
                    params={**RUN_PARAMS, **(sess.get("params") or {})},
                    run_profile=profile)
        # AUDIT 03-2: the token budget was dead — `token_cap` could not be set
        # through the API and `tokens_used` was never written, so
        # budget_exceeded's token clause could never bind. Parse the cap here
        # (0/absent = uncapped, as documented) and charge usage per turn in
        # _run_loop.
        try:
            _token_cap = int(float((body or {}).get("token_cap") or 0))
        except (TypeError, ValueError):
            return JSONResponse({"error": "token_cap must be a number"},
                                status_code=400)
        run = _runs.create(mission, sess["id"], workspace=workspace,
                           profile=profile, token_cap=max(0, _token_cap),
                           budget_hours=budget_hours)
        run["spec"] = None          # compiled by the run loop, see _compile_spec
        _runs.save(run)
        sess["run_id"] = run["id"]
        sessions.save(sess)
        _run_tasks[run["id"]] = asyncio.create_task(_run_loop(run["id"]))
        return run

    @app.get("/api/runs")
    async def list_runs():
        """Run history, newest first — the v2 dashboard's spine."""
        from . import runs as _runs
        out = []
        try:
            base = _runs._runs_dir()
            for d in sorted(base.iterdir(), reverse=True):
                r = _runs.load(d.name)
                if r is None:
                    continue
                out.append({"id": r["id"], "status": r.get("status"),
                            "mission": str(r.get("mission", ""))[:140],
                            "workspace": r.get("workspace", ""),
                            "iteration": r.get("iteration", 0),
                            # IMP-8: the history list can say WHY, not just that
                            # it stopped — "finished" and "gave up" look alike
                            # without this.
                            "stop_reason": _runs.stop_reason(r)})
                if len(out) >= 40:
                    break
        except Exception:
            pass
        return out

    @app.get("/api/memory")
    async def memory_list(kind: str = ""):
        """The memory trust surface: every learned rule, inspectable.

        `kind` filters server-side so a UI tab does not have to know the
        kinds; the sort (most proven first) is the same order the store
        injects, so the top of the list is what the model is being told.
        """
        rows = _memory_store().all()
        if kind:
            rows = [m for m in rows if m.get("kind") == kind]
        rows.sort(key=lambda m: (m.get("outcome_score", 0),
                                 m.get("seen_count", 0)), reverse=True)
        for m in rows:
            m.pop("vec", None)          # 768 floats of noise for a UI
        return rows

    @app.patch("/api/memory/{mid}")
    async def memory_edit(mid: str, body: dict | None = None):
        """Correct one learned rule. The store takes its lock for the whole
        read-modify-write, so an edit cannot lose a concurrent score."""
        store = _memory_store()
        fields = {k: v for k, v in (body or {}).items()
                  if k in store.EDITABLE}
        if not fields:
            return JSONResponse(
                {"error": "nothing to change — send one of: "
                 + ", ".join(store.EDITABLE)}, status_code=400)
        try:
            row = await asyncio.to_thread(store.update, mid, **fields)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        if row is None:
            return JSONResponse({"error": "no such memory"}, status_code=404)
        row = dict(row)
        row.pop("vec", None)
        return row

    @app.delete("/api/memory/{mid}")
    async def memory_forget(mid: str):
        gone = await asyncio.to_thread(_memory_store().delete, mid)
        if not gone:
            return JSONResponse({"error": "no such memory"}, status_code=404)
        return {"remaining": len(_memory_store().all())}

    @app.delete("/api/memory")
    async def memory_prune(body: dict | None = None):
        """Forget a selection. `ids` is required and must be non-empty: a
        prune that lost its list must not empty the store."""
        ids = [str(i) for i in ((body or {}).get("ids") or []) if str(i)]
        if not ids:
            return JSONResponse(
                {"error": "ids: a non-empty list of memory ids is required "
                 "(use DELETE /api/memory/{id} for one)"}, status_code=400)
        gone = await asyncio.to_thread(_memory_store().delete_many, ids)
        return {"removed": gone, "remaining": len(_memory_store().all())}

    @app.get("/api/backup")
    async def get_backup():
        """Settings + methods + memory as ONE versioned JSON document.

        IMP-12: moving to a new machine, or recovering from a bad experiment,
        used to mean copying several files by hand and knowing where they live.
        `vec` is stripped from memory rows — it is derived from the text (768
        floats per row) and retrieval falls back to lexical matching without
        it, so including it would bloat the file for nothing.
        """
        from . import __version__, app_settings
        from . import methods as _methods
        rows = _memory_store().all()
        for m in rows:
            m.pop("vec", None)
        return {"rigma_backup": BACKUP_VERSION,
                "app_version": __version__,
                "created_at": _now(),
                "settings": app_settings.load(),
                "methods": _methods.user_methods(),
                "memory": rows}

    @app.post("/api/restore")
    async def post_restore(body: dict | None = None):
        """Validate a backup document and apply it. Nothing is written until
        the WHOLE document has passed, and an unknown version is refused
        outright rather than half-applied."""
        from . import app_settings
        from . import memory as _mem
        from . import methods as _methods
        doc = body if isinstance(body, dict) else {}
        got = doc.get("rigma_backup")
        if got != BACKUP_VERSION:
            return JSONResponse(
                {"error": f"unknown backup version {got!r}; this build "
                          f"restores version {BACKUP_VERSION}"},
                status_code=400)

        # --- validate EVERYTHING before writing ANYTHING ---
        patch = doc.get("settings") or {}
        if not isinstance(patch, dict):
            return JSONResponse({"error": "settings: must be an object"},
                                status_code=400)
        if patch:
            _, err = app_settings.validate(patch)
            if err:
                return JSONResponse({"error": err}, status_code=400)
        docs = doc.get("methods") or []
        if not isinstance(docs, list):
            return JSONResponse({"error": "methods: must be a list"},
                                status_code=400)
        normalized = []
        for i, m in enumerate(docs):
            full, errs = _methods.validate_user(
                m if isinstance(m, dict) else {})
            if errs:
                return JSONResponse(
                    {"error": f"method {i}: " + "; ".join(errs)},
                    status_code=400)
            normalized.append(full)
        try:
            rows = _mem.clean_rows(doc.get("memory") or [])
        except ValueError as e:
            return JSONResponse({"error": f"memory: {e}"}, status_code=400)

        # --- apply: snapshot, then write; a failure puts the snapshot back ---
        #
        # A11 / R3-3: the validate pass above is all-or-nothing, but the APPLY
        # pass was not. Settings were saved, then each method was written with a
        # plain `write_text`, then memory was replaced. An OSError on the Nth
        # method (full disk, permission fault) left settings and the first N-1
        # methods applied and memory untouched, and the client saw a bare 500
        # with no idea how far it got.
        #
        # Multi-file all-or-nothing is not a filesystem primitive, so this is an
        # undo log: capture the exact bytes of every file the restore will touch,
        # write through the stores' OWN writers (so the on-disk format cannot
        # drift from `app_settings.replace` / `methods.save_user` /
        # `MemoryStore.restore`), and put every captured byte back if any write
        # fails. It is NOT a temp-file rename transaction, and deliberately so:
        # `MemoryStore.restore` must keep its cross-process lock, and staging
        # would mean re-implementing three serializers here and bypassing that
        # lock. The one thing that is best-effort is the rollback itself — the
        # same full disk that failed the write can fail the write-back, and that
        # is reported in the error rather than hidden. A process crash mid-apply
        # would still leave a partial store; no scheme without a journal survives
        # that, and the journal is not worth a new format here.
        #
        # A11c: the region below runs in ONE worker thread and holds the memory
        # store's `_xlock` for its whole length — see `_apply_restore`. The
        # snapshot and the rollback used to run outside any lock, so a memory
        # committed between them was reverted by the rollback.
        store = _memory_store()
        # OD-15: settings are ALWAYS a target now. A true replace resets the
        # keys the document omits even when it carries `settings: {}`, so the
        # file is written on every restore and must be in the undo log on every
        # restore. The methods the document does not name are added to the log
        # inside `_apply_restore`, which is where the deletion set is resolved.
        targets: list[tuple[str, object]] = [
            ("settings", app_settings.settings_path())]
        for full in normalized:
            targets.append((f"method {full.get('id')}",
                            _methods._method_file(full["id"])))
        targets.append(("memory", store.path))
        try:
            before, after, deleted = await asyncio.to_thread(
                _apply_restore, store, targets, patch, normalized, rows)
        except _RestoreFailed as e:
            return JSONResponse({"error": str(e)}, status_code=500)
        return {"restored": True, "version": BACKUP_VERSION,
                "methods": len(normalized),
                "deleted": deleted,
                "memory": {"before": before, "after": after},
                "settings": app_settings.load()}

    @app.get("/api/runs/active")
    async def active_run():
        from . import runs as _runs
        r = _runs.active()
        if r is None:
            return {}
        r["log_tail"] = await asyncio.to_thread(_runs.get_log_tail, r["id"], 40)
        r.update(_runs.load_live(r["id"]))
        r["plan"] = _runs.read_plan(r["id"])
        r["stop_reason"] = _runs.stop_reason(r)
        r["budget"] = _runs.budget_snapshot(r)
        return r

    @app.get("/api/runs/{rid}")
    async def get_run(rid: str):
        from . import runs as _runs
        r = _runs.load(rid)
        if r is None:
            return JSONResponse({"error": "no such run"}, status_code=404)
        r["log_tail"] = _runs.get_log_tail(rid, 40)
        r["plan"] = _runs.read_plan(rid)
        r.update(_runs.load_live(rid))
        r["stop_reason"] = _runs.stop_reason(r)
        r["budget"] = _runs.budget_snapshot(r)
        return r

    @app.get("/api/runs/{rid}/log")
    async def get_run_log(rid: str):
        from . import runs as _runs
        try:
            return {"log": (_runs.run_dir(rid) / "progress.md").read_text(
                encoding="utf-8")}
        except Exception:
            return {"log": ""}

    @app.post("/api/runs/{rid}/stop")
    async def stop_run(rid: str):
        from . import runs as _runs
        r = _runs.load(rid)
        if r is None:
            return JSONResponse({"error": "no such run"}, status_code=404)
        task = _run_tasks.get(rid)
        if task:
            task.cancel()
        # AUDIT F31: docs/audit-2026-09-04-full.md — cancelling the asyncio task
        # does nothing to the children start_job detached. Without this, Stop
        # left `python train.py` holding VRAM and its port, and after a restart
        # the in-process id table was gone so kill_job answered "no such job"
        # for an orphan that was still running.
        #
        # AUDIT 03-3: scope it to THIS run's jobs. kill_all_jobs killed every
        # background job in the process — including a download the owner had
        # started in an unrelated chat, which then reported a nonzero exit with
        # nothing saying who killed it. The process shutdown hook still calls
        # kill_all_jobs, where there is no other owner left to protect.
        try:
            from . import tools as _tk
            killed = _tk.kill_jobs_for_run(rid)
            if killed:
                _log.info("stop_run %s: killed %d background job(s)", rid, killed)
        except Exception:
            _log.exception("stop_run: killing background jobs failed")
        if r.get("status") in ("running", "paused"):
            _runs.set_status(r, "stopped", "stopped by user")
        return _runs.load(rid)

    def _fire_triggers(session, trace, *, user_spoke: bool) -> list[str]:
        """Run the method's trigger rules for the turn that just ended.
        Mutates `session` (pending nudges, trigger state) and returns any
        notices the caller must attach to msg["notice"]. Pure logic lives in
        triggers.py; this is only the plumbing that feeds it real events."""
        from . import methods as _methods, triggers as _trig
        # Consumed unconditionally: a rule set that has no trigger rules (or a
        # method whose rules were just removed) must not leave the stamp behind
        # for a LATER method's rules to fire on (AUDIT F46).
        applied = str(session.pop("_method_applied", "") or "")
        # Consumed unconditionally for the same reason (AUDIT 03-1): the stamp
        # belongs to the turn that just ended. _llm_turn set it before it
        # consumed pending_nudges, and by the time this hook runs the nudges
        # are gone — this is the only evidence that the turn was triggered.
        triggered = bool(session.pop("_turn_was_triggered", False))
        m = _methods.get(str(session.get("method") or ""))
        if not m or not any(r.get("kind") == "trigger"
                            for r in m.get("rules") or []):
            return []                       # the overwhelmingly common case
        state = session.get("trigger_state") or _trig.new_state()
        turn = len([mm for mm in session.get("messages") or []
                    if mm.get("role") == "assistant"])
        events = []
        if applied:
            events.append({"kind": "method_applied", "method": applied,
                           "tool": "", "path": "", "turn": turn,
                           "by_trigger": triggered, "user_spoke": user_spoke})
        events += [{"kind": "tool_ran", "tool": t.get("name"),
                    "path": str((t.get("args") or {}).get("path") or ""),
                    "turn": turn, "by_trigger": triggered,
                    "user_spoke": user_spoke}
                   for t in trace or []]
        events.append({"kind": "turn_ended", "tool": "", "path": "",
                       "turn": turn, "by_trigger": triggered,
                       "user_spoke": user_spoke})
        notices, nudges = [], list(session.get("pending_nudges") or [])
        for ev in events:
            actions, state = _trig.evaluate(m, ev, state)
            for a in actions:
                if a.get("notice"):
                    notices.append(a["notice"])
                if a["mode"] == "nudge" and a.get("text"):
                    if a["text"] not in nudges:
                        nudges.append(a["text"])
                elif a["mode"] == "run":
                    # A trigger that RUNS a macro still obeys the confirm
                    # policy, and honouring that needs the user present --
                    # so surface it as an offer rather than acting alone.
                    macro = next((x for x in m.get("macros") or []
                                  if x.get("id") == a.get("macro")), None)
                    if macro:
                        notices.append(
                            f"Rule '{a['rule']}' suggests running "
                            f"'{macro.get('label')}' — the button is above "
                            "the message box.")
            user_spoke = False      # only the first event of a turn counts
        session["trigger_state"] = state
        session["pending_nudges"] = nudges[-3:]
        return notices

    async def _macro_drive_turn(session) -> str:
        """One real agentic turn for a macro `prompt` step: same generator and
        same idle watchdog as an autonomous run. Returns the assistant text."""
        await _drain_turn(session)
        fresh = sessions.load(session["id"]) or session
        session["messages"] = fresh.get("messages", [])
        return next((str(mm.get("content") or "")
                     for mm in reversed(session["messages"])
                     if mm.get("role") == "assistant"), "")

    def _macro_tool_ctx(session) -> dict:
        return {"allow_code": bool(session.get("allow_code")),
                "confirm_exec": bool(session.get("confirm_exec")),
                "allow_absolute_reads": bool(
                    session.get("allow_absolute_reads")),
                "allow_outbound_post": bool(
                    session.get("allow_outbound_post")),
                "allow_absolute_writes": bool(
                    session.get("allow_absolute_writes")),
                # OD-2: a macro step's ctx must carry the session's write
                # roots too, or a macro copy/move to an allowlisted folder
                # would fail where the same call in a chat succeeds.
                "write_allowlist": list(
                    session.get("write_allowlist") or []),
                "workspace": session.get("workspace") or "",
                "session_id": session.get("id", "")}

    methods_api.register(app, sse=_sse, drive_turn=_macro_drive_turn,
                         aux_complete=_aux_complete,
                         tool_ctx_for=_macro_tool_ctx)
    # the trigger hook is a closure inside build_app; expose it so a test can
    # drive the REAL wiring instead of trusting it matches triggers.py's
    # unit tests
    app.state.fire_triggers = _fire_triggers
    # same reason: the turn drain's cancellation contract is a closure, so a
    # test drives the REAL one with a scripted engine generator (AUDIT 03-4)
    app.state.drain_turn = _drain_turn

    @app.get("/api/mcp")
    async def mcp_status():
        """Configured/running MCP servers + the tools they contribute."""
        from . import mcp_client
        try:
            if not mcp_client.load_config():
                return {"configured": [], "running": [], "failed": {},
                        "tools": [],
                        "hint": f"add servers in {mcp_client.config_path()}"}
            return await asyncio.to_thread(
                lambda: mcp_client.manager().status())
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    def _run_control_refusal(rid: str, r: dict) -> str:
        """Why a pause/resume/inject must be refused, or "" if it is honest.

        AUDIT 03-6: all three used to write the field and return the run
        without consulting the status or `_run_tasks`, so resume on a `done`
        run answered 200, inject answered {"queued": true} for guidance nothing
        would ever consume, and pause left `paused: true` on a terminal run.
        A control request is only honest when a driver will service it."""
        status = r.get("status")
        if status not in ("running", "paused"):
            return f"run is {status} — restart it first"
        t = _run_tasks.get(rid)
        if t is None or t.done():
            return "run has no driver — restart it first"
        return ""

    @app.post("/api/runs/{rid}/pause")
    async def pause_run(rid: str):
        from . import runs as _runs
        r = _runs.load(rid)
        if r is None:
            return JSONResponse({"error": "no such run"}, status_code=404)
        refusal = _run_control_refusal(rid, r)
        if refusal:
            return JSONResponse({"error": refusal}, status_code=409)
        r["paused"] = True
        _runs.save(r)
        return r

    @app.post("/api/runs/{rid}/resume")
    async def resume_run(rid: str):
        from . import runs as _runs
        r = _runs.load(rid)
        if r is None:
            return JSONResponse({"error": "no such run"}, status_code=404)
        refusal = _run_control_refusal(rid, r)
        if refusal:
            return JSONResponse({"error": refusal}, status_code=409)
        r["paused"] = False
        _runs.save(r)
        return r

    @app.post("/api/runs/{rid}/restart")
    async def restart_run(rid: str):
        """Reattach a loop to a terminal run. Everything a run needs survives
        on disk (run.json, plan.json, spec, transcript, artifacts) — yet a
        crash or reboot used to convert a 19-hour job into total loss. The
        plan is reconciled against reality first, so restarting is idempotent
        and even a stalled run can be retried after the owner fixes the
        environment."""
        import time as _time

        from . import runs as _runs
        r = _runs.load(rid)
        if r is None:
            return JSONResponse({"error": "no such run"}, status_code=404)
        if r.get("status") not in _runs.RESTARTABLE:
            return JSONResponse(
                {"error": f"run is {r.get('status')} — only "
                          f"{', '.join(sorted(_runs.RESTARTABLE))} restart"},
                status_code=409)
        a = _runs.active()
        if a is not None and a.get("id") != rid:
            return JSONResponse({"error": "another run is active — stop it "
                                          "first"}, status_code=409)
        s = st.server_running()
        if s is None or s.get("unloaded"):
            return JSONResponse({"error": "no model is loaded — load one "
                                          "first"}, status_code=409)
        sess = sessions.load(r.get("session_id", ""))
        if sess is None:
            return JSONResponse({"error": "the run's chat session was "
                                          "deleted"}, status_code=409)
        # reconcile the plan against the DISK: any step whose artifact now
        # verifies is done, whatever the plan file says — same "server
        # decides doneness" principle as the live loop
        recovered = []
        for st_ in (r.get("spec") or {}).get("steps", []):
            ok_, _why = _mission_mod.verify_step(st_, r.get("workspace", ""))
            if ok_ and st_.get("artifact"):
                for t in _runs.read_plan(rid):
                    if (t.get("text") == st_.get("description")
                            and t.get("status") == "pending"):
                        _runs.plan_complete(rid, t["id"])
                        recovered.append(t["id"])
        # rehydrate volatile loop state
        #
        # AUDIT 03-7: the per-ATTEMPT counters matter as much as the streaks.
        # A run restarted while `frozen` re-froze after one freeze instead of
        # two (frozen_streak survived); a run that had spent both completion
        # challenges kept `verified_once=True`, so its first task_complete was
        # accepted and it was written `done` with steps still pending and no
        # deliverable checked — the exact "declares victory with work
        # outstanding" failure the challenge gate exists to stop.
        r.update(status="running", paused=False, error_streak=0,
                 lazy_streak=0, completion_checked=False,
                 force_completion=False, _verify_pending=False,
                 _challenge_pending=False, _step_turns=0, _cur_step_id=None,
                 _reflected_err=False, _reflected_lazy=False,
                 frozen_streak=0, verified_once=False,
                 completion_challenges=0, _echo_streak=0,
                 _paused_at=0,
                 halt_reason="", stop_reason="")
        # a used-up or nearly-used-up clock gets a grace hour — a restart
        # exists to finish work, not to instantly re-die on the old deadline
        if r.get("deadline", 0) < _time.time() + 900:
            r["deadline"] = _time.time() + 3600
        # ...and the SAME grace for the step budget. A run halted at MAX_ITERS
        # is in RESTARTABLE, so this endpoint flipped it to running, repointed
        # active.json and returned {"restarted": true} — and the loop's first
        # budget check halted it again, forever, because nothing resets
        # `iteration`. Each press also re-persisted plan reconciliation,
        # appended another never-consumed RESUMED steer and re-ran the memory
        # harvest over an unchanged action trace (AUDIT F45).
        if r.get("iteration", 0) >= _runs.iter_ceiling(r):
            r["iter_ceiling"] = (r.get("iteration", 0)
                                 + _runs.RESTART_ITER_GRACE)
        done = _runs.done_summary(rid)
        nxt = _runs.next_pending(rid) or "verify the work and finish"
        r.setdefault("steer_queue", []).append(
            "RESUMED after an interruption. Nothing was lost."
            + (f" Already done: {done}." if done else "")
            + f" Continue with: {nxt}. Do NOT restart earlier steps.")
        # the ONE deliberate terminal -> running transition (runs.save keeps
        # terminal sticky so a stale loop snapshot can never do this by accident)
        _runs.save(r, revive=True)
        _runs._atomic_write(_runs._active_path(), json.dumps({"id": rid}))
        # the run's finally-block cleared the session's mission linkage
        sess["mission"] = sess.get("mission") or _mission_mod.spec_block(
            r.get("spec") or {}, r.get("mission", "")) or r.get("mission", "")
        sess["run_id"] = rid
        # R3-7: the LAST unguarded whole-row save on the run path. `sess` is
        # loaded above and then the plan reconciliation runs, so a user who types
        # into this chat in the meantime loses that message to this write. The
        # mutations are re-applied to the fresh row on a lost race, which is
        # exactly what `_save_guarded` exists for (R3-2).
        await _save_guarded(sess)
        _run_tasks[rid] = asyncio.create_task(_run_loop(rid))
        return {"restarted": True, "recovered_steps": recovered,
                "next": nxt}

    @app.post("/api/runs/{rid}/inject")
    async def inject_run(rid: str, body: dict):
        from . import runs as _runs
        r = _runs.load(rid)
        if r is None:
            return JSONResponse({"error": "no such run"}, status_code=404)
        # AUDIT 03-6: guidance queued onto a run no driver will service is
        # silently discarded, but the caller is told {"queued": true}.
        refusal = _run_control_refusal(rid, r)
        if refusal:
            return JSONResponse({"error": refusal}, status_code=409)
        note = str((body or {}).get("message", "")).strip()
        if not note:
            return JSONResponse({"error": "message required"}, status_code=400)
        if r.get("pending_question"):
            # the model paused itself with ask_user — this message IS the
            # answer: frame it as one, clear the question, wake the run
            q = r["pending_question"].get("q", "")
            note = f"ANSWER to your question ({q[:200]}): {note}"
            r["pending_question"] = None
            r["paused"] = False
        r.setdefault("steer_queue", []).append(note)
        _runs.save(r)
        return {"queued": True}

    def _stop_mcp():
        try:
            from . import mcp_client
            if mcp_client._manager is not None:
                mcp_client._manager.stop_all()
        except Exception:
            pass

    async def _stop_run_tasks():
        """Cancel background run loops when the app goes down. Without this an
        orphaned loop keeps driving a run against an engine that is gone."""
        tasks = [t for t in _run_tasks.values() if not t.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            # actually WAIT for them: cancel() only requests. Returning
            # immediately raced the loop teardown against each task's
            # CancelledError handler — the status write that marks the run
            # "stopped" often never ran, leaving run.json at "running".
            await asyncio.wait(tasks, timeout=10)
        _run_tasks.clear()

    def _start_keepalive():
        """The idle auto-unload poller.

        IMP-5: always running, and it re-reads the setting every poll, so the
        Settings switch takes effect without a restart. When the timeout is 0
        (the default) the loop does nothing but sleep. Returns the task so
        lifespan can cancel it: an un-cancelled loop keeps polling while the
        app is shutting down."""
        async def _loop():
            from . import app_settings
            from . import server_ops
            while True:
                await asyncio.sleep(KEEPALIVE_POLL_SECS)
                mins = app_settings.idle_unload_minutes()
                if mins <= 0:
                    continue          # switched off: never unload
                s = st.read_state()
                if not s or s.get("unloaded"):
                    continue
                # AUDIT F14: docs/audit-2026-09-04-full.md — never unload out
                # from under work. `activity["last"]` was stamped only at
                # request arrival by the chat route and the /v1 proxy, so an
                # autonomous run (which reaches the engine through _llm_turn on
                # the internal client) looked idle and got its engine killed
                # mid-flight; the run then retried against a dead port and
                # ended "stalled". A single chat turn whose prefill outlasts
                # the window died the same way — PREFILL_SECS allows 420s.
                if _run_tasks or _streaming:
                    activity["last"] = _now()
                    continue
                if activity["last"] and _now() - activity["last"] > mins * 60:
                    if switch_lock.acquire(blocking=False):
                        try:
                            await asyncio.to_thread(server_ops.perform_unload)
                            telemetry["tg"] = None
                        except Exception as e:
                            # A9: this was `pass`, so a failed unload left the card
                            # occupied and said nothing about why. `perform_unload`
                            # records `unloaded` only on success, so the idle state
                            # is left exactly as it was and the next poll retries;
                            # only the reason is new. It is a warning, not an
                            # exception trace: the engine is still up and the turn
                            # path is unaffected.
                            _log.warning("idle auto-unload failed, engine left "
                                         "loaded: %s", e)
                        finally:
                            switch_lock.release()
        return asyncio.create_task(_loop())

    def _proxy_body(body: bytes, content_type: str) -> bytes:
        """The request bytes the engine sees, with Rigma's tool-call parameter
        layer applied — and ONLY when the request carries `tools`.

        This proxy is otherwise a byte-for-byte passthrough, deliberately: the
        test that guards it posts raw bytes with odd spacing, and a creative
        request must not be flattened by a temperature that exists to make
        tool-call SYNTAX deterministic. At the engine's stock ~0.8 an IQ-quant
        model's call syntax drifts and the strict parser misses it (live
        2026-07-20; the same request parsed clean on replay), which is exactly
        the case `tools` marks. A body that is not JSON, or carries no tools,
        is forwarded untouched, and the RESPONSE is never touched at all — a
        streaming reply is still streamed straight through.
        """
        if "json" not in content_type.lower():
            return body
        try:
            doc = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            return body
        if not isinstance(doc, dict):
            return body
        # B7d: `tools` was tested for TRUTHINESS, so `"abc"`, `{"a": 1}` and `1`
        # all took the merge path and the engine received re-serialised JSON
        # instead of the caller's exact bytes. Only a NON-EMPTY LIST is a tool
        # request.
        tools = doc.get("tools")
        if not isinstance(tools, list) or not tools:
            return body
        # Weakest to strongest: model card < RUN_PARAMS < caller. RUN_PARAMS is
        # the same layer Rigma's own turns use, and the caller's own values
        # always win, so an agent that sets temperature itself is untouched.
        layer = sessions.effective_params({}, {"params": RUN_PARAMS},
                                          _model_defaults())
        merged = {**layer, **doc}
        if merged == doc:
            return body          # nothing to add: keep the exact bytes
        return json.dumps(merged, ensure_ascii=False).encode("utf-8")

    @app.api_route("/v1/{path:path}",
                   methods=["GET", "POST", "OPTIONS", "DELETE"])
    async def proxy(request: Request, path: str):
        activity["last"] = _now()   # keep-alive: external agents count too
        await _ensure_loaded()      # auto-reload if idle-unloaded
        if request.method == "POST":
            # the CLI chat, harness turns and external agents come through
            # here unpinned, so llama-server picks their slot: whatever chat
            # slot 0 held may have been replaced (permanent delete, 2026-11-02)
            _note_slot0(None)
        headers = {k: v for k, v in request.headers.items()
                   if k.lower() not in _HOP_HEADERS}
        upstream = client.build_request(
            request.method, f"/v1/{path}", headers=headers,
            content=_proxy_body(await request.body(),
                                request.headers.get("content-type", "")))

        def _engine_down(e: Exception) -> JSONResponse:
            # AUDIT 01-4: an OpenAI-compatible client parses the body as JSON.
            # Letting httpx.ConnectError escape produced Starlette's plain-text
            # 500, so aider/Cline/Continue reported a decode error instead of
            # "the engine is down" — the chat route already says it properly.
            return JSONResponse(
                {"error": {"message": f"the engine is unreachable: {e}",
                           "type": "upstream_error"}},
                status_code=502)

        try:
            resp = await client.send(upstream, stream=True)
        except httpx.HTTPError as e:
            return _engine_down(e)
        media = resp.headers.get("content-type", "application/json")
        # pass upstream headers through (ratelimit, cors, etc.); drop hop-by-hop
        out_headers = {k: v for k, v in resp.headers.items()
                       if k.lower() not in _HOP_HEADERS
                       and k.lower() != "content-type"}
        if "text/event-stream" in media:
            async def gen():
                try:
                    async for chunk in resp.aiter_raw():
                        yield chunk
                finally:
                    await resp.aclose()
            return StreamingResponse(gen(), status_code=resp.status_code,
                                     media_type=media, headers=out_headers)
        try:
            body = await resp.aread()
        except httpx.HTTPError as e:
            await resp.aclose()
            return _engine_down(e)
        await resp.aclose()
        return Response(content=body, status_code=resp.status_code,
                        media_type=media, headers=out_headers)

    return app


def run_ui(public_port: int, upstream_port: int,
           host: str = "127.0.0.1") -> None:
    """Serve the UI on `host`.

    `host` exists for containers. Runpod's proxy cannot reach 127.0.0.1, so a
    pod needs 0.0.0.0 (deploy/runpod/), and the platform's own pod workflow is
    "bind 0.0.0.0 and declare the port". It stays an explicit opt-in because
    0.0.0.0 also means every host that can route here. The ENGINE is not
    affected: models.py pins llama-server to loopback regardless, so only the
    UI is ever reachable from off-box.

    THE TERMINAL IS THE OTHER VIEW (owner request 2026-10-23). Logging is
    installed HERE, before the app is built, because nothing else in Rigma
    installed a handler: `_log.info` went nowhere and only third-party loguru
    (fastembed's missing-model errors) reached the console, which made a healthy
    server look broken. `uvicorn.run` then calls `dictConfig` with
    `disable_existing_loggers: False` and touches only its own loggers, so this
    root handler survives — and `log_level="warning"` keeps uvicorn's own access
    log out of the way of the activity lines this exists to show.
    """
    import uvicorn

    from . import console_log

    console_log.install()
    _log.info("ui on http://%s:%d - engine on 127.0.0.1:%d",
              host, public_port, upstream_port)
    uvicorn.run(build_app(upstream_port, host=host), host=host, port=public_port,
                log_level="warning")
