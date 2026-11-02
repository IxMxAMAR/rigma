from __future__ import annotations

import json
import logging
import platform
import time
from pathlib import Path

import typer

from .probe import probe_hardware
from .registry import Registry
from .resolve import ResolveError, resolve

# A8b-n1: the CLI path needs a log trace for the same reason the server path has
# one. `up` writes to stderr, which is the terminal in the foreground and
# `~/.rigma/logs/detached-<port>.log` for `--detach` (see `_detached_log_path`),
# so a WARNING here is diagnosable after the fact on both.
_log = logging.getLogger(__name__)

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback(invoke_without_command=True)
def _main(ctx: typer.Context,
          version: bool = typer.Option(False, "--version",
                                       help="Print rigma version and exit")):
    if version:
        from . import __version__
        typer.echo(f"rigma {__version__}")
        raise typer.Exit(0)
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit(0)


def _listening_pid(port: int):
    """The pid LISTENing on `port` on ANY address, or None.

    AUDIT F16-1: the bind probe in `_port_holder` is address-specific. On
    Windows a bind to 127.0.0.1:port SUCCEEDS while another process already
    listens on 0.0.0.0:port, because the two addresses do not overlap unless
    SO_EXCLUSIVEADDRUSE is set — so the psutil fallback, which only ran after a
    bind FAILURE, never ran in exactly the case it was written for.
    """
    try:
        import psutil
        for c in psutil.net_connections(kind="tcp"):
            if (c.laddr and c.laddr.port == port and c.status == "LISTEN"
                    and c.pid):
                return c.pid
    except Exception:
        pass
    return None


def _port_holder(port: int) -> str:
    import socket
    free = False
    with socket.socket() as s:
        # Windows-only: makes the probe bind conflict with a wildcard listener
        # on the same port instead of silently overlapping it (see above).
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            try:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            except OSError:
                pass
        try:
            s.bind(("127.0.0.1", port))
            free = True
        except OSError:
            pass
        except OverflowError:
            # R3-CLI-2: `bind` raises OverflowError — NOT OSError — for a port
            # outside 0..65535. Every call site iterates `(port, port - 1)`, so
            # `--port 0` asked about port -1 and `--port 70000` about 69999, and
            # both escaped as an uncaught traceback instead of this function's
            # own "port N is already in use" sentence. Treated as "not free":
            # an unusable number must not read as an available one.
            pass
    # Consult the OS regardless of how the bind went: a wildcard listener on
    # this port is a conflict even when our specific-address bind succeeded.
    pid = _listening_pid(port)
    if pid is not None:
        try:
            import psutil
            name = psutil.Process(pid).name()
        except Exception:
            name = "unknown"
        return f" (held by pid {pid}: {name})"
    return "" if free else " (holder unknown)"


rag_app = typer.Typer(no_args_is_help=True)
app.add_typer(rag_app, name="rag",
              help="Chat with your documents (Raggity sidecar).")

run_app = typer.Typer(no_args_is_help=True)
app.add_typer(run_app, name="run",
              help="Autonomous long-running jobs (give it a mission, walk away).")

session_app = typer.Typer(no_args_is_help=True)
app.add_typer(session_app, name="session",
              help="Inspect a chat and change what it may do.")


@session_app.command("list")
def session_list(limit: int = typer.Option(20, "--limit",
                                           help="how many chats to show")):
    """Recent chats, with whether each one may run shell commands and code."""
    from . import sessions
    for s in sessions.list_sessions()[:max(1, int(limit))]:
        full = sessions.load(s["id"]) or {}
        flag = "exec" if full.get("confirm_exec") else "    "
        typer.echo(f"{s['id']}  {flag}  {str(s.get('title') or '')[:60]}")


@session_app.command("exec")
def session_exec(
    session_id: str = typer.Argument(..., help="chat id (see: rigma session list)"),
    on: bool = typer.Option(False, "--on", help="allow shell/code in this chat"),
    off: bool = typer.Option(False, "--off",
                             help="revoke it (the default, and the safe one)"),
):
    """Show or change whether one chat may run shell commands and code.

    AUDIT 13-3 made spawning a process its OWN grant: `allow_code` alone no
    longer runs anything, because the destructive-command regex is only an
    advisory text check and a wrapper can decode past it. The product default
    is OFF, so this command is the way to grant it from the CLI. The UI toggle
    is a separate frontend change.
    """
    from . import sessions
    if on and off:
        typer.echo("pick one of --on / --off")
        raise typer.Exit(1)
    s = sessions.load(session_id)
    if s is None:
        typer.echo(f"no such session: {session_id}")
        raise typer.Exit(1)
    if not on and not off:
        typer.echo(f"{session_id}: execution is "
                   f"{'granted' if s.get('confirm_exec') else 'off'}")
        return
    want = bool(on)
    if bool(s.get("confirm_exec")) == want:
        typer.echo(f"{session_id}: execution is already "
                   f"{'granted' if want else 'off'}")
        return
    s["confirm_exec"] = want
    try:
        sessions.save(s, base_rev=s.get(sessions.REV_KEY))
    except sessions.StaleWriteError:
        # Another writer (the browser, or a turn in flight) moved the row on.
        # Writing the stale snapshot anyway would drop their change.
        typer.echo("the session changed while this ran — nothing was written; "
                   "try again")
        raise typer.Exit(1) from None
    typer.echo(f"{session_id}: execution {'granted' if want else 'revoked'}")


memory_app = typer.Typer(no_args_is_help=True)
app.add_typer(memory_app, name="memory",
              help="See, correct and forget what Rigma learned.")


@memory_app.command("list")
def memory_list(kind: str = typer.Option("", "--kind",
                                         help="only this kind of memory"),
                limit: int = typer.Option(50, "--limit")):
    """Every learned rule, most proven first (the order it is injected in)."""
    from .memory import MemoryStore
    from .runtime import rigma_home
    store = MemoryStore(rigma_home() / "memory" / "memories.jsonl")
    rows = store.all()
    if kind:
        rows = [m for m in rows if m.get("kind") == kind]
    rows.sort(key=lambda m: (m.get("outcome_score", 0),
                             m.get("seen_count", 0)), reverse=True)
    if not rows:
        typer.echo("no memories yet"
                   + (f" of kind {kind}" if kind else ""))
        return
    for m in rows[:max(1, int(limit))]:
        typer.echo(f"{str(m.get('id', '?')):<12} {str(m.get('kind', '')):<9} "
                   f"score {int(m.get('outcome_score', 0)):>3} "
                   f"seen {int(m.get('seen_count', 0)):>3}  "
                   f"{str(m.get('text', ''))[:80]}")


@memory_app.command("forget")
def memory_forget(
    memory_id: str = typer.Argument(..., help="id (see: rigma memory list)"),
):
    """Delete one learned rule. Takes the store's lock, like every writer."""
    from .memory import MemoryStore
    from .runtime import rigma_home
    store = MemoryStore(rigma_home() / "memory" / "memories.jsonl")
    if not store.delete(memory_id):
        typer.echo(f"no such memory: {memory_id}")
        raise typer.Exit(1)
    typer.echo(f"forgot {memory_id} ({len(store.all())} left)")


def _run_server_base() -> str:
    from . import state as st
    s = st.read_state()
    if s is None:
        typer.echo("Rigma isn't running — start it first with: rigma up")
        raise typer.Exit(1)
    return f"http://127.0.0.1:{s['public_port']}"


def _active_run_id() -> str:
    import httpx
    r = httpx.get(_run_server_base() + "/api/runs/active", timeout=10).json()
    if not r:
        typer.echo("no active run")
        raise typer.Exit(1)
    return r["id"]


def _response_error(r) -> str:
    """The error sentence out of a run-control response, never a traceback."""
    try:
        body = r.json()
    except Exception:
        return str(r.status_code)
    if isinstance(body, dict) and body.get("error"):
        return str(body["error"])
    return str(r.status_code)


def _run_action(rid: str, path: str, ok_message: str,
                payload: dict | None = None) -> None:
    """POST one run-control action and claim success only when it succeeded.

    AUDIT F08-2: stop/pause/resume/steer discarded the response and always
    echoed success, so a 409/500 (the run had already finished, or the id went
    stale between the lookup and the POST) told the user the autonomous run was
    off while it kept iterating and spending budget. In a script, exit 0 was
    taken as proof the run stopped.
    """
    import httpx
    r = httpx.post(_run_server_base() + f"/api/runs/{rid}/{path}",
                   json=payload, timeout=15)
    if r.status_code != 200:
        typer.echo("error: " + _response_error(r))
        raise typer.Exit(1)
    typer.echo(ok_message)


@run_app.command("start")
def run_start(mission: str = typer.Argument(..., help="the job to accomplish"),
              hours: float = typer.Option(8.0, "--hours",
                                          help="time budget (safety cap)"),
              workspace: str = typer.Option("", "--workspace",
                                            help="folder the model works in"),
              profile: str = typer.Option("all", "--profile",
                                          help="all|no-network|no-delete|confined"),
              effort: str = typer.Option("on", "--effort",
                                         help="reasoning: on|auto|off "
                                              "(on = plan each step, best quality)")):
    """Hand the model a mission; it plans, works, logs, and compacts on its own
    until it finishes or a safety cap trips. Survives closing the browser."""
    import httpx
    r = httpx.post(_run_server_base() + "/api/runs",
                   json={"mission": mission, "budget_hours": hours,
                         "workspace": workspace, "profile": profile,
                         "effort": effort}, timeout=30)
    if r.status_code != 200:
        typer.echo("error: " + r.json().get("error", str(r.status_code)))
        raise typer.Exit(1)
    run = r.json()
    typer.echo(f"started run {run['id']}  (budget {hours}h, profile {profile})")
    typer.echo("watch:  rigma run log -f     status: rigma run status")
    typer.echo("steer:  rigma run steer \"…\"   stop:   rigma run stop")


@run_app.command("status")
def run_status():
    """Show the active run's status, progress, and pending plan."""
    import httpx
    r = httpx.get(_run_server_base() + "/api/runs/active", timeout=10).json()
    if not r:
        typer.echo("no active run")
        return
    typer.echo(f"{r['status'].upper()}  iter {r.get('iteration', 0)}  "
               f"errors {r.get('error_streak', 0)}  "
               f"mission: {r.get('mission', '')[:60]}")
    pend = [t for t in r.get("plan", []) if t.get("status") == "pending"]
    if pend:
        typer.echo("pending: " + "; ".join(f"#{t['id']} {t['text']}"
                                           for t in pend[:6]))
    if r.get("log_tail"):
        typer.echo(r["log_tail"])


@run_app.command("stop")
def run_stop():
    """Stop the active run."""
    rid = _active_run_id()
    _run_action(rid, "stop", f"stopped run {rid}")


@run_app.command("pause")
def run_pause():
    """Pause the active run (frees the GPU without losing progress)."""
    rid = _active_run_id()
    _run_action(rid, "pause", "paused — resume with: rigma run resume")


@run_app.command("resume")
def run_resume():
    """Resume a paused run."""
    rid = _active_run_id()
    _run_action(rid, "resume", "resumed")


@run_app.command("steer")
def run_steer(message: str = typer.Argument(..., help="guidance for the model")):
    """Inject guidance used on the next step — course-correct without stopping."""
    rid = _active_run_id()
    _run_action(rid, "inject", "guidance queued for the next step",
                payload={"message": message})


@run_app.command("log")
def run_log(follow: bool = typer.Option(False, "-f", "--follow",
                                        help="stream new entries live")):
    """Print the run's progress log (the model's journal)."""
    import time as _t

    import httpx
    rid = _active_run_id()
    base = _run_server_base()
    seen = 0
    while True:
        log = httpx.get(base + f"/api/runs/{rid}/log", timeout=15).json().get(
            "log", "")
        if len(log) > seen:
            typer.echo(log[seen:], nl=False)
            seen = len(log)
        if not follow:
            break
        try:
            r = httpx.get(base + f"/api/runs/{rid}", timeout=10).json()
            if r.get("status") not in ("running", "paused", "waiting_approval"):
                typer.echo(f"\n[run {r.get('status')}]")
                break
        except Exception:
            pass
        _t.sleep(2)


@rag_app.command("add")
def rag_add(path: str = typer.Argument(..., help="Folder or file to index")):
    """Add a folder to the knowledge base and index it."""
    from pathlib import Path as _P

    from . import rag as _rag

    if not _P(path).exists():
        typer.echo(f"path does not exist: {path}")
        raise typer.Exit(1)
    srcs = _rag.add_source(path)
    typer.echo(f"sources: {len(srcs)}")
    if _rag.raggity_cmd() is None:
        typer.echo("raggity not installed — pip install raggity[server]")
        raise typer.Exit(1)
    typer.echo(_rag.ingest().strip())


@rag_app.command("ask")
def rag_ask(question: str = typer.Argument(...)):
    """Ask a question grounded in your indexed documents."""
    from . import rag as _rag
    from . import state as st

    if st.server_running() is None:
        typer.echo("model not running — start it first: rigma up")
        raise typer.Exit(1)
    _rag.ensure_sidecar()
    a = _rag.ask(question)
    prefix = ("(abstained — not enough evidence in your documents)\n"
              if a.get("abstained") else "")
    typer.echo(prefix + a.get("answer", ""))
    cites = a.get("citations") or []
    if cites:
        typer.echo(f"[{len(cites)} citation(s)]")


@rag_app.command("status")
def rag_status():
    """Sidecar health and indexed sources."""
    from . import rag as _rag

    port = _rag.recorded_sidecar_port()
    h = _rag.sidecar_health(port) if port else None
    if h is None:
        typer.echo("rag sidecar: not running")
    else:
        typer.echo(f"rag sidecar: ok (raggity {h.get('version')}, "
                   f"{h.get('documents')} chunks)")
    for s in _rag.load_sources():
        typer.echo(f"  source: {s}")


@rag_app.command("stop")
def rag_stop():
    """Stop the RAG sidecar."""
    from . import rag as _rag

    typer.echo("stopped" if _rag.stop_sidecar() else "not running")


def _profile(reg: Registry):
    return probe_hardware(reg.gpus)


@app.command()
def update():
    """Fetch the latest community combo registry (and engine pin) from
    GitHub."""
    from .registry import update_registry
    from .runtime import _engines_manifest, update_engines_manifest_result

    before = Registry.load()
    dest = update_registry()
    after = Registry.load()
    typer.echo(f"registry updated -> {dest}")
    typer.echo(f"models {len(before.models)} -> {len(after.models)}; "
               f"combos {len(before.combos)} -> {len(after.combos)}")
    # engine pin rides the same update: llama.cpp ships weekly, pip doesn't
    old_v = _engines_manifest().get("version", "?")
    typer.echo(_engine_pin_line(old_v, update_engines_manifest_result()))


def _engine_pin_line(old_v: str, res) -> str:
    """One line for the engine half of `rigma update` (A6).

    Every failure used to print "(no newer pin published)", so an offline user or a
    failed download was told the pin was current. Each outcome now says what
    actually happened, in the CLI's one-line voice."""
    from .runtime import (MANIFEST_CURRENT, MANIFEST_NETWORK, MANIFEST_UNSAVED,
                          MANIFEST_UNUSABLE)
    if res.status == MANIFEST_CURRENT:
        return f"engine pin: {old_v} (already current)"
    if res.status == MANIFEST_NETWORK:
        return f"engine pin: {old_v} (could not reach the network — not checked)"
    if res.status == MANIFEST_UNUSABLE:
        return (f"engine pin: {old_v} (the published pin was fetched but is "
                f"unusable)")
    if res.status == MANIFEST_UNSAVED:
        return (f"engine pin: {old_v} (fetched {res.version or '?'} but could not "
                f"save it)")
    return f"engine pin: {old_v} -> {res.version or '?'}"


def _port_status(port: int) -> str:
    """Who is LISTENing on `port`, or "" — READ-ONLY.

    Deliberately not `_port_holder`: that one binds the port to probe it, and
    `rigma doctor` must not touch a running server's port at all. This only
    asks the OS who is already there.
    """
    pid = _listening_pid(port)
    if pid is None:
        return ""
    try:
        import psutil
        return f"pid {pid}: {psutil.Process(pid).name()}"
    except Exception:
        return f"pid {pid}"


def _engine_row(backend: str, os_name: str) -> dict:
    """Is the pinned engine for this backend on disk? Never downloads."""
    from . import runtime
    try:
        man = runtime._engines_manifest()
    except Exception as e:
        return {"id": "engine", "state": "warn",
                "detail": f"cannot read the engine pin: {e}",
                "remedy": "run `rigma update` to fetch a fresh pin"}
    key = f"{os_name}/{backend}"
    if key not in (man.get("assets") or {}):
        return {"id": "engine", "state": "warn",
                "detail": f"no pinned engine build for {key}",
                "remedy": "run `rigma plan --explain` and pick a supported "
                          "backend, then `rigma update`"}
    root = runtime.rigma_home() / "engines" / man["version"] / backend
    exe = root / ("llama-server.exe" if os_name == "windows"
                  else "llama-server")
    if exe.exists():
        return {"id": "engine", "state": "ok",
                "detail": f"{backend} engine {man['version']} present",
                "remedy": ""}
    return {"id": "engine", "state": "warn",
            "detail": f"{backend} engine {man['version']} is not downloaded",
            "remedy": "run `rigma up` — it downloads and verifies the engine "
                      "on first run (`rigma up --dry-run` previews it)"}


def _model_present(gguf) -> bool:
    """Is this gguf on disk, in either the managed or the custom models dir?"""
    from . import hangar, runtime
    if (runtime.rigma_home() / "models" / gguf.file).exists():
        return True
    try:
        return (hangar.custom_dir() / gguf.file).exists()
    except Exception:
        return False


def _doctor_rows() -> list[dict]:
    """Every cheap pre-flight check, as {id, state, detail, remedy} rows.

    Never downloads, never binds a port, never starts or stops anything: a
    doctor with side effects is worse than none. `state` is ok / warn / fail,
    and only `fail` is fatal — a missing download is a warn, because `rigma up`
    fetches it.
    """
    from . import state as st
    rows: list[dict] = []
    reg = Registry.load()
    try:
        p = _profile(reg)
    except Exception as e:
        return [{"id": "hardware", "state": "fail",
                 "detail": f"the hardware probe failed: {e}",
                 "remedy": "repair the GPU driver, then run `rigma reprobe`"}]

    # --- GPU backend ---
    if not p.gpus:
        rows.append({"id": "gpu", "state": "fail",
                     "detail": "no GPU detected",
                     "remedy": "install or repair the GPU driver; Rigma needs "
                               "a Vulkan, ROCm or CUDA device"})
        backend = "vulkan"
    else:
        g = p.gpus[0]
        backs = ", ".join(g.backends or []) or "no compute backend"
        rows.append({"id": "gpu",
                     "state": "ok" if g.backends else "fail",
                     "detail": f"{g.name} ({g.slug}) — {backs}",
                     "remedy": "" if g.backends
                     else "update the GPU driver so a Vulkan/ROCm/CUDA "
                          "backend is exposed"})
        backend = (g.backends or ["vulkan"])[0]

    # --- engine binary ---
    rows.append(_engine_row(backend, getattr(p, "os", "windows")))

    # --- model on disk ---
    gguf = None
    size_gb = 0.0
    try:
        rp = resolve(p, reg, use_case="general")
    except ResolveError as e:
        rows.append({"id": "model", "state": "fail",
                     "detail": f"no model fits this machine: {e}",
                     "remedy": "run `rigma plan --explain`; free VRAM/RAM or "
                               "install a smaller model from the Models page"})
    except Exception as e:
        rows.append({"id": "model", "state": "warn",
                     "detail": f"could not resolve a model: {e}",
                     "remedy": "run `rigma plan --explain` for the reason"})
    else:
        gguf, size_gb = rp.gguf, rp.gguf.bytes / 2**30
        if _model_present(rp.gguf):
            rows.append({"id": "model", "state": "ok",
                         "detail": f"{rp.model_slug} ({rp.gguf.quant}, "
                                   f"{size_gb:.1f} GB) is on disk",
                         "remedy": ""})
        else:
            rows.append({"id": "model", "state": "warn",
                         "detail": f"{rp.model_slug} ({size_gb:.1f} GB) is "
                                   "not downloaded yet",
                         "remedy": "run `rigma up` — it downloads and verifies "
                                   "the model on first run"})

    # --- ports (read-only: doctor must not disturb a running server) ---
    port = 11500
    holder = _port_status(port)
    s = st.read_state()
    if holder and s and int(s.get("public_port", 0) or 0) == port:
        rows.append({"id": "port", "state": "ok",
                     "detail": f"Rigma is already running on :{port}",
                     "remedy": ""})
    elif holder:
        rows.append({"id": "port", "state": "warn",
                     "detail": f"port {port} is in use ({holder})",
                     "remedy": f"stop that process, or run `rigma up --port "
                               f"{port + 1}`"})
    else:
        rows.append({"id": "port", "state": "ok",
                     "detail": f"port {port} is free", "remedy": ""})

    # --- disk space ---
    free = float(getattr(p, "disk_free_gb", 0) or 0)
    need = 10.0 + (0.0 if gguf is None or _model_present(gguf) else size_gb)
    if free < 5:
        rows.append({"id": "disk", "state": "fail",
                     "detail": f"only {free:.1f} GB free",
                     "remedy": "free at least 5 GB; the engine plus a model "
                               "will not fit otherwise"})
    elif free < need:
        rows.append({"id": "disk", "state": "warn",
                     "detail": f"{free:.1f} GB free, about {need:.0f} GB "
                               "wanted for the first download",
                     "remedy": "free some space, or install a smaller model "
                               "from the Models page"})
    else:
        rows.append({"id": "disk", "state": "ok",
                     "detail": f"{free:.1f} GB free", "remedy": ""})

    # --- mcp.json parse ---
    from . import mcp_client
    mp = mcp_client.config_path()
    if not mp.exists():
        rows.append({"id": "mcp", "state": "ok",
                     "detail": "no mcp.json (no MCP servers configured)",
                     "remedy": ""})
    else:
        try:
            raw = json.loads(mp.read_text(encoding="utf-8"))
        except ValueError as e:
            rows.append({"id": "mcp", "state": "warn",
                         "detail": f"mcp.json does not parse: {e}",
                         "remedy": f"fix the JSON at {mp} — Rigma ignores a "
                                   "bad file, so every MCP tool silently "
                                   "disappears"})
        except OSError as e:
            rows.append({"id": "mcp", "state": "warn",
                         "detail": f"cannot read mcp.json: {e}",
                         "remedy": f"check permissions on {mp}"})
        else:
            if not isinstance(raw, dict):
                rows.append({"id": "mcp", "state": "warn",
                             "detail": "mcp.json is not a JSON object",
                             "remedy": f"make {mp} an object with an "
                                       "`mcpServers` key"})
            else:
                servers = raw.get("mcpServers") or {}
                rows.append({"id": "mcp", "state": "ok",
                             "detail": f"{len(servers)} MCP server(s) "
                                       "configured",
                             "remedy": ""})
    return rows


@app.command()
def doctor(as_json: bool = typer.Option(False, "--json",
                                        help="machine-readable rows")):
    """Run every cheap pre-flight check, with the exact remedy for each.

    One line per check. Exits non-zero only on a hard failure: a missing
    download is a warning, not a failure, because `rigma up` fetches it.
    """
    rows = _doctor_rows()
    if as_json:
        typer.echo(json.dumps(rows, indent=2))
    else:
        for r in rows:
            typer.echo(f"{r['state']:<4} {r['id']:<7} {r['detail']}")
            if r.get("remedy"):
                typer.echo(f"     fix: {r['remedy']}")
    if any(r["state"] == "fail" for r in rows):
        raise typer.Exit(1)


@app.command("engine-runtimes")
def engine_runtimes(as_json: bool = typer.Option(False, "--json",
                                                 help="machine-readable rows")):
    """Which ENGINE RUNTIME can serve here: llama.cpp, or vLLM.

    "Backend" means two other things in this tool — the llama.cpp COMPUTE
    backend (vulkan/cuda/rocm/cpu, see `rigma doctor`) and the agent HARNESS
    backend (native/dsh/mcode, see `rigma harness`). This is the third axis:
    WHICH PROGRAM serves the API. llama.cpp is always the default and nothing
    here changes that.

    vLLM cannot run on this machine today (Windows; its stated requirement is
    OS: Linux) and saying so precisely is the point — "not installed" and
    "installed but unsupported here" have different remedies, and on an AMD
    host a wrong Python version installs the CUDA wheel silently. Never
    downloads, never installs, never launches anything.
    """
    from . import server_ops

    rows = server_ops.available_engine_runtimes()
    if as_json:
        typer.echo(json.dumps(rows, indent=2))
        return
    for r in rows:
        state = "available" if r["available"] else f"unavailable ({r['state']})"
        typer.echo(f"{r['engine']:<9} {state}")
        typer.echo(f"          {r['reason']}")


@app.command()
def engines(as_json: bool = typer.Option(False, "--json",
                                         help="machine-readable rows")):
    """Which engine BINARY is actually on disk, and what else you have registered.

    R3-ENG-1. Rigma used to identify its engine by the manifest's version STRING,
    which is a claim about what was downloaded rather than a fact about what is
    there. On the owner's machine four directories all sat under
    `~/.rigma/engines/b9867/` — all claiming to be the pin — and one of them was a
    third-party fork ~1,800 builds newer. This runs `--version` on each and says
    what it really is.

    A build that is NOT the pin is not an error: it is the only way some models can
    run at all (see `rigma engine-register`). It is reported so that a calibration,
    a bug report and a support question all refer to the same binary.
    """
    from . import engine_build, engine_registry, runtime

    man = runtime._engines_manifest()
    pinned = str(man.get("version", ""))
    rows = []

    for backend in ("vulkan", "rocm", "cuda", "cpu"):
        exe = _engine_server_exe_for(backend)
        if exe is None:
            continue
        b, ok = engine_build.verify_engine(exe, pinned)
        rows.append({
            "kind": "pinned", "backend": backend, "path": str(exe),
            "build": b.build, "identity": b.identity if b.ok else "",
            "version": b.version, "commit": b.commit, "ok": b.ok,
            "is_pin": ok,
            "detail": (f"the pin ({pinned})" if ok else
                       f"NOT the pin ({pinned})" if b.ok else b.reason),
        })

    for e in sorted(engine_registry.load().values(), key=lambda x: x.name):
        b = engine_build.cached_build(e.exe) if e.exe.exists() else None
        rows.append({
            "kind": "registered", "backend": e.backend or "(any)",
            "name": e.name, "path": e.path,
            "build": b.build if b else None,
            "identity": b.identity if (b and b.ok) else "",
            "version": b.version if b else "", "commit": b.commit if b else "",
            "ok": bool(b and b.ok), "is_pin": False,
            "source": e.source, "note": e.note,
            "types": sorted(e.types) if e.types_known else None,
            "detail": (b.reason if (b and not b.ok) else
                       "the binary is missing" if not e.exe.exists() else
                       e.source or "registered by hand"),
        })

    if as_json:
        typer.echo(json.dumps(rows, indent=2))
        return
    if not rows:
        typer.echo("no engine is downloaded yet (`rigma up` fetches the pinned one)")
        return
    for r in rows:
        label = r.get("name") or r["backend"]
        typer.echo(f"{r['kind']:<10} {label:<22} {r['identity'] or '-':<22} "
                   f"{r['detail']}")
    unpinned = [r for r in rows if r["kind"] == "pinned" and not r["is_pin"]]
    if unpinned:
        typer.echo("")
        typer.echo("note: a directory claiming to hold the pin holds a different "
                   "build. That is allowed — some models need a fork — but any "
                   "calibration measured on it is not a measurement of the pin.")


def _engine_server_exe_for(backend: str):
    """The pinned `llama-server` for a backend, or None if it is not downloaded."""
    from . import runtime
    import os
    man = runtime._engines_manifest()
    if f"{_os_key()}/{backend}" not in (man.get("assets") or {}):
        return None
    root = runtime.rigma_home() / "engines" / str(man.get("version", "")) / backend
    exe = root / ("llama-server.exe" if os.name == "nt" else "llama-server")
    if exe.exists():
        return exe
    return next(root.rglob(exe.name), None) if root.exists() else None


@app.command("engine-register")
def engine_register(
    name: str = typer.Argument(..., help="handle to refer to this build by"),
    path: str = typer.Argument(..., help="path to its llama-server binary"),
    backend: str = typer.Option("", "--backend", "-b",
                                help="compute backend it serves (default: any)"),
    source: str = typer.Option("", "--source",
                               help="where it came from, e.g. 'owner/repo branch X'"),
    note: str = typer.Option("", "--note", help="why it is here"),
    types: str = typer.Option("", "--types",
                              help="comma-separated ggml type ids it accepts; "
                                   "'scan' reads them from --reference"),
    reference: str = typer.Option("", "--reference",
                                  help="a GGUF to prove it can load, with --types scan"),
):
    """Register an engine build that is not the pin (R3-ENG-3).

    Some models cannot run on mainline llama.cpp AT ALL, and not because it is old:
    `Ternary-Bonsai-2-27B-PQ2_0` uses `GGML_TYPE_PQ2_0 = 142`, private to
    PrismML-Eng/llama.cpp, while mainline numbers its types only up to 42. No
    mainline build, however new, will load it. Registering the fork is how that
    becomes supported instead of a hand-edit inside `~/.rigma/engines/`.

    Rigma never downloads it. A registered engine is one YOU obtained and vouched
    for, which is why `ENGINE_URL_ALLOWLIST` is untouched and the pin stays the
    default for everything else.

    `--types scan --reference model.gguf` runs the build against a real file and
    records which types it accepts, so later selection is decided by measurement
    rather than by a version guess.
    """
    from . import engine_build, engine_registry

    exe = Path(path)
    if not exe.exists():
        typer.echo(f"no such file: {exe}")
        raise typer.Exit(2)

    b = engine_build.read_build(exe)
    known: list[int] = []
    types_known = False
    if types.strip().lower() == "scan":
        if not reference:
            typer.echo("--types scan needs --reference <a .gguf this build loads>")
            raise typer.Exit(2)
        from .gguf_meta import read_tensor_index
        try:
            idx = read_tensor_index(Path(reference))
        except Exception as e:
            typer.echo(f"could not read {reference}: {e}")
            raise typer.Exit(2)
        if not idx.types_complete:
            typer.echo(f"{reference}'s tensor table was cut short; cannot record "
                       f"its types as this build's capability")
            raise typer.Exit(2)
        # A reference model proves the build accepts THAT model's types, not that it
        # accepts only those. A llama.cpp fork is mainline plus additions — verified
        # on the owner's PrismML build, which loads ordinary mainline models
        # (RVN-Q3_K_M, SmolLM2-Q2_K) as well as its own ternary file. Recording the
        # scan alone would therefore mark a perfectly good engine as unable to load
        # every mainline model, so the mainline baseline is included and said out
        # loud rather than assumed silently.
        from .engine_compat import KNOWN_TYPES
        scanned = set(idx.type_counts)
        known = sorted(set(KNOWN_TYPES) | scanned)
        types_known = True
        typer.echo(f"  scanned {len(scanned)} type(s) from {Path(reference).name}; "
                   f"assuming mainline's {len(KNOWN_TYPES)} as well "
                   f"(a fork is mainline plus additions)")
    elif types.strip():
        try:
            known = sorted({int(t) for t in types.replace(" ", "").split(",") if t})
        except ValueError:
            typer.echo(f"--types must be comma-separated integers: {types!r}")
            raise typer.Exit(2)
        types_known = True

    engine_registry.register(engine_registry.CustomEngine(
        name=name, path=str(exe), backend=backend, source=source, note=note,
        types=known, types_known=types_known))

    typer.echo(f"registered {name}")
    typer.echo(f"  binary: {b.identity if b.ok else b.reason}")
    if types_known:
        from . import engine_compat
        typer.echo("  accepts: " + ", ".join(
            f"{engine_compat.type_name(t)}={t}" for t in known))
    else:
        typer.echo("  accepts: not recorded — Rigma will not rule it in or out "
                   "until you record them (`--types scan --reference <gguf>`)")


@app.command("engine-forget")
def engine_forget(name: str = typer.Argument(...)):
    """Remove a registered engine. The pin is never affected."""
    from . import engine_registry
    if not engine_registry.forget(name):
        typer.echo(f"no engine registered as {name!r}")
        raise typer.Exit(1)
    typer.echo(f"forgot {name}")


@app.command()
def harness(backend: str = typer.Option(None, "--backend", "-b",
                                        help="check only this one"),            as_json: bool = typer.Option(False, "--json")):
    """Check each agent backend against the build Rigma was verified with.

    The failure this exists for: an external agent updates underneath Rigma.
    Rigma absorbs an ADDITIVE change to its event schema on purpose, so every
    turn still looks fine — and a RENAMED one degrades quietly, with tool calls
    simply ceasing to appear while the reply still arrives. Nothing in a turn
    would say so. This does.
    """
    # Imported HERE, not at module level: this function is named `harness`, so a
    # module-level `from . import harness` would be shadowed by it.
    from . import harness as seam

    rows = seam.conformance(backend)
    if not rows:
        typer.echo(f"no such backend: {backend}")
        raise typer.Exit(1)
    if as_json:
        typer.echo(json.dumps(rows, indent=2))
        # R3-CLI-1: the drift exit code applies to the JSON branch too. The
        # comment below records that this command "used to exit 0 either way —
        # so `rigma harness && ...` was a green light"; the fix landed only in
        # the human branch, because this `return` sits above it. A script that
        # parses the JSON is exactly the caller that cannot see the printed
        # word DRIFTED, so it is the one that most needs the status.
        _exit_on_drift(rows)
        return
    for r in rows:
        if not r["installed"]:
            state = "not installed"
        elif r["drift"] is True:
            state = (f"DRIFTED - verified against {r['verified']}, "
                     f"found {r['version']}")
        elif r["drift"] is False:
            state = f"ok ({r['version']})"
        elif r.get("built_in"):
            # Rigma's own loop: shipped with Rigma, so there is no separate build
            # it could have drifted from. "unverified" here made the built-in read
            # as the least trustworthy option on the list, which is backwards.
            state = "built in - this build, nothing to drift from"
        else:
            state = "unverified - no build of this has been checked"
        typer.echo(f"{r['name']:<8} {state}")
    # Drift is the one outcome this command exists to surface, and it used to
    # exit 0 either way — so `rigma harness && ...` was a green light on a
    # backend whose event schema nobody has checked. `unverified` (drift is
    # None) stays a success on purpose: nobody can say anything changed.
    _exit_on_drift(rows)


def _exit_on_drift(rows) -> None:
    """Exit 1 when any backend drifted, for BOTH output shapes.

    R3-CLI-1: shared rather than duplicated, because the JSON branch returning
    above the human branch's check is exactly how this went wrong the first
    time. `drift is True` only — an unverified backend (`None`) stays a success,
    since "nobody has checked" is not "something changed"."""
    if any(r.get("drift") is True for r in rows):
        raise typer.Exit(1)


@app.command()
def plan(use_case: str = typer.Option("general", "--use-case"),
         model: str = typer.Option(None, "--model"),
         explain: bool = typer.Option(False, "--explain"),
         verify: bool = typer.Option(
             False, "--verify",
             help="Ask the engine itself what the plan will use, instead of "
                  "trusting Rigma's arithmetic"),
         refuse: bool = typer.Option(
             False, "--refuse",
             help="With --verify, exit non-zero when the engine cannot load "
                  "the model or the plan provably does not fit, instead of "
                  "only explaining the divergence")):
    """Show what `rigma up` would run, and why."""
    _require_verify_for_refuse(refuse, verify)
    reg = Registry.load()
    try:
        rp = resolve(_profile(reg), reg, use_case=use_case, model_override=model)
    except ResolveError as e:
        typer.echo(str(e))
        raise typer.Exit(1) from None
    typer.echo(f"model:   {rp.model_slug} ({rp.gguf.quant}, "
               f"{rp.gguf.bytes / 2**30:.1f} GB)")
    typer.echo(f"backend: {rp.backend}   origin: {rp.origin}")
    typer.echo(f"flags:   {rp.flags.model_dump()}")
    if explain:
        for line in rp.explain:
            typer.echo(f"  {line}")
        # The full placement receipt, one term per line. `rigma up` keeps the
        # one-line summary because it prints `explain` on every launch; asking
        # for --explain is asking for the budget, and every term of it.
        for line in rp.placement:
            typer.echo(f"  {line}")
    if verify:
        _verify_plan_or_explain(rp, refuse=refuse)


def _require_verify_for_refuse(refuse: bool, verify: bool) -> None:
    """`--refuse` is the lever on the `--verify` gate, so it needs the gate.

    A5c: the gate's logic was right and tested, but no tree declared the
    option, so `refuse=True` had no production caller. Adding the option and
    then letting it sit inert without `--verify` would be the same class of
    bug a second time: a user who types `--refuse` believes a launch is being
    gated, and nothing is. Refused as a usage error (exit 2, like typer's own
    unknown-option), naming the flag that is missing.
    """
    if refuse and not verify:
        typer.echo("--refuse only means something with --verify: it turns the "
                   "divergence --verify reports into a refusal to launch.")
        raise typer.Exit(2)


class _VerifyRefused(typer.Exit):
    """`--verify --refuse` said no (A5c).

    A subclass of `typer.Exit` so the CLI still exits 1, but DISTINCT because
    `typer.Exit` is a `RuntimeError` and `up`'s fallback ladder catches
    `RuntimeError` to try the next candidate. Left as a bare `typer.Exit`, the
    refusal was swallowed as a failed launch and the ladder quietly served a
    smaller model — the opposite of "refuse to launch", and the same
    silently-serve-something-else failure R3-ENG-3 fixed. A refusal is a
    decision, not a fallback.
    """


def _verify_plan_or_explain(rp, *, refuse: bool = False) -> None:
    """R3-MEM-1: check the plan against the engine's own measurement.

    Rigma's VRAM figure is a formula over GGUF metadata that nothing has ever
    validated. The pinned llama.cpp ships `llama-fit-params`, which does a
    no-alloc dummy load and reports exact per-device accounting against real free
    memory. This runs it and prints both numbers.

    It never blocks a launch: a disagreement is worth telling the user about, but
    the two numbers are not the same quantity, and refusing to start on a
    modelling difference would be worse than starting.

    `refuse=True` is the caller opting into a block — the `--refuse` lever
    (A5c) on the `--verify` gate. It fires only on evidence that is the
    engine's own: a file the engine refuses to load, or a plan that provably
    does not fit. A model-side note is still shown and still never refuses.
    """
    from . import hangar, memtruth
    from pathlib import Path
    server_exe = _engine_server_exe(rp)
    if server_exe is None:
        typer.echo("verify: the pinned engine is not downloaded "
                   "(`rigma up` fetches it first)")
        return
    # Resolved from the PLAN, not from state: `rigma plan --verify` has to work
    # before anything is running, which is the whole point of a pre-flight check.
    model_path = hangar.models_dir() / rp.gguf.file
    if not Path(model_path).exists():
        typer.echo(f"verify: {rp.gguf.file} is not downloaded yet "
                   "(`rigma up` fetches it first)")
        return
    # R3-ENG-2/4: can this engine load this model AT ALL? Asked before the memory
    # oracle, because a file the engine cannot open makes the memory question moot —
    # and the oracle would report it as a load failure after doing real work, which is
    # how the owner met this: an opaque `invalid ggml type 142. should be in [0, 42)`.
    #
    # The engine's own `[0, N)` bound is measured, not assumed, so the verdict is for
    # THIS build rather than for mainline in general. Only the ENGINE's refusal may
    # refuse (A5): a model-side note is printed for the user but never blocks a launch,
    # because it is a heuristic known to be wrong for fork quant types.
    _compat_note = _engine_compat_note(model_path, server_exe, rp.backend)
    if _compat_note:
        typer.echo(_compat_note)
        if refuse and _compat_note_refuses(_compat_note):
            raise _VerifyRefused(1)
    res, disagree = memtruth.verify_plan(
        rp, str(model_path), server_exe,
        os_free_probe=_adapter_vram_used_mb)
    if res.primary is None:
        typer.echo(f"verify: {res.reason}")
        return
    d = res.primary
    typer.echo(f"verify:  engine measures {d.self_mb} MiB "
               f"(model {d.model} + context {d.context} + compute {d.compute}) "
               f"against {d.free} MiB free of {d.total} MiB")
    # When the two readings disagree, the engine's verdict was made against a
    # number that was wrong, so printing "fits" would state a conclusion the
    # evidence does not support — the whole point of the cross-check.
    if res.reason.startswith("the engine reports"):
        typer.echo("         engine's own fit verdict: UNRELIABLE (see below)")
    else:
        typer.echo(f"         engine's own fit verdict: "
                   f"{'fits' if res.ok else 'DOES NOT FIT'}"
                   + (f" (target margin {res.target_mb} MiB)"
                      if res.target_mb else ""))
    if disagree:
        typer.echo(f"         {disagree}")
    if not res.ok and res.reason and not res.reason.startswith("the engine reports"):
        typer.echo(f"         {res.reason}")
    if refuse and not res.ok:
        raise _VerifyRefused(1)


# `_engine_type_count` returns this when the engine could not be asked at all: no
# `llama-fit-params` oracle beside the server, or the probe itself raised. It is NOT
# the same answer as `None`. `None` means the engine RAN and did not refuse the file,
# which is a verdict ("it loads"); this means there is no verdict.
class _Unasked:
    """The type of `_ENGINE_UNASKED`; one instance exists, as a sentinel."""
    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "_ENGINE_UNASKED"


_ENGINE_UNASKED = _Unasked()

# The engine's own refusal is the only compat note that may trip `--refuse` (A5). A
# model-side note is shown to the user but must NOT refuse: the model-side heuristic is
# known to be wrong for fork quant types, and an engine that cannot be asked (a fork
# build shipping no `llama-fit-params`) is exactly the case where refusing would block
# a model the fork loads.
_ENGINE_REFUSAL_BANNER = "verify: THIS ENGINE CANNOT LOAD THIS MODEL"
_MODEL_SIDE_BANNER = ("verify: the engine could not be asked — this is an UNVERIFIED "
                      "model-side check")


def _compat_note_refuses(note: str) -> bool:
    """Whether a compat note is the ENGINE's own refusal, i.e. may trip `--refuse`."""
    return note.startswith(_ENGINE_REFUSAL_BANNER)


def _engine_compat_note(model_path, server_exe, backend: str) -> str:
    """Whether this engine can load this model, as a printable note (R3-ENG-2/4).

    Returns "" when it can, or when the answer is not knowable — an unknown is never
    printed as a problem, because a false warning about a model that loads fine is
    worse than no warning.

    The engine's type-table size is read from its own `should be in [0, N)` error by
    running the cheap `llama-fit-params` oracle, so the bound describes THIS build:
    the pinned b9867 accepts ids below 42 and therefore rejects Q2_0 = 42, which
    exists on master only.

    The model side is checked first (base order): an unreadable file is an unknown, not
    a verdict, and a file the model-side heuristic is happy with needs no engine probe.
    Only when it flags a problem is the engine asked, and then the ENGINE's answer is
    authoritative — it may load a file the model-side check calls unloadable. The
    model-side verdict is used as a refusal ONLY when the engine cannot be asked; that
    note carries `_MODEL_SIDE_BANNER` and does NOT trip `--refuse`
    (`_compat_note_refuses`), because the model-side heuristic is known to be wrong for
    fork quant types and an unaskable engine (a fork build with no `llama-fit-params`)
    is exactly the case where refusing would block a model the fork loads.

    What A5 actually fixed, honestly: a model the engine CAN load was never reported
    unloadable on the ordinary path — a non-None `_engine_type_count` means the engine
    really did refuse (`memtruth.load_error` is set only on a load failure). The real
    defects were (1) the stale model-side `c` printed under the engine's banner when
    the explanation re-read raised, and (2) `None` conflating "the engine loaded it"
    with "the engine could not be asked", which would have made the model-side fallback
    reintroduce the original false alarm.
    """
    from . import engine_compat

    # The model side first, exactly as before: unreadable is an unknown, not a verdict.
    try:
        c = engine_compat.check_gguf(model_path)
    except Exception:
        return ""
    if c.ok:
        return ""

    # The model side says it needs something mainline lacks. Before saying so, ASK THE
    # ENGINE — a registered fork may load this file perfectly well. Three answers: a
    # count (it refused), None (it ran and did not refuse — it loads), or
    # _ENGINE_UNASKED (no oracle / probe died). Collapsing the last two is what let the
    # model-side guess masquerade as the engine's verdict.
    count = _engine_type_count(server_exe, model_path)
    if count is None:
        # The engine ran and did not refuse the file: it loads. Authoritative, and it
        # overrides the model-side guess — a registered fork may load a file the
        # model-side check calls unloadable, and warning about a model that loads is
        # exactly the false alarm this must not produce.
        return ""

    if count is _ENGINE_UNASKED:
        # No engine answer is available, so the model-side heuristic is all there is.
        # Print it, but under a banner that says it is unverified and that the refuse
        # gate will not act on.
        return _compat_lines(_MODEL_SIDE_BANNER, c.reason, c.advice,
                             "model-side heuristic (the engine could not be asked)")

    # The engine refused the file. Re-read the histogram and let `check_engine` explain
    # it, so the reason names THIS engine's bound rather than mainline's.
    try:
        from .gguf_meta import read_tensor_index
        idx = read_tensor_index(model_path)
        c = engine_compat.check_engine(idx.type_counts, engine_type_count=count,
                                       backend=backend, complete=idx.types_complete)
    except Exception:
        # The engine refused, but the histogram could not be re-read to say which type.
        # The REFUSAL still stands — it is the engine's own measured answer, and base
        # behaviour refused here — so return an engine-sourced note, not "" and never
        # the model-side guess.
        return _compat_lines(
            _ENGINE_REFUSAL_BANNER,
            f"the engine refused this file: its type table ends at {count}, so it "
            f"rejects any type id at or above that",
            "",
            "the engine's own type-table bound")
    if c.ok:
        return ""
    return _compat_lines(_ENGINE_REFUSAL_BANNER, c.reason, c.advice,
                         "the engine's own type-table bound")


def _compat_lines(banner: str, reason: str, advice: str, source: str) -> str:
    """The printable compat note, ending with WHERE the verdict came from."""
    lines = [banner, f"         {reason}"]
    if advice:
        lines.append(f"         fix: {advice}")
    lines.append(f"         source: {source}")
    return "\n".join(lines)


def _engine_type_count(server_exe, model_path) -> int | None | _Unasked:
    """The engine's `GGML_TYPE_COUNT`, read from its own refusal to load a model.

    llama.cpp prints `should be in [0, N)` where N is the binary's compiled-in type
    count, which fingerprints which enum it was built from — 42 for the pinned
    b9867, 43 for current mainline, 144 for the PrismML fork. There is no flag or API
    that reports it (the research checked), so a deliberate failed load is the only
    way to ask.

    Returns that count when the engine REFUSED the file, `None` when the engine ran
    and did NOT refuse it (so the file loads), or `_ENGINE_UNASKED` when the engine
    could not be asked at all. The last two are different answers and must not be
    conflated.

    Cheap: `llama-fit-params` does no allocation and rejects an unloadable file in
    about a tenth of a second.
    """
    from . import engine_compat, memtruth
    exe = memtruth.fit_params_bin(server_exe)
    if exe is None:
        return _ENGINE_UNASKED
    try:
        res = memtruth.run_fit(str(exe), ["-m", str(model_path), "-c", "512",
                                          "-ngl", "1"], timeout=30.0)
    except Exception:
        return _ENGINE_UNASKED
    return engine_compat.parse_type_count(getattr(res, "load_error", "") or "")


def _adapter_vram_used_mb() -> float | None:
    """Dedicated VRAM in use across all processes, from the OS.

    Needed because the engine's own reading is not trustworthy on every platform:
    measured on ROCm/Windows, `llama-fit-params` reported 16,140 MiB free on a
    16,304 MiB card that had 13,149 MiB in use. The OS counter is the tiebreak.
    None where it cannot be read, which leaves the engine's figure alone.
    """
    try:
        from .probe import gpu_used_mb
        return gpu_used_mb()
    except Exception:
        return None


def _engine_server_exe(rp) -> Path | None:
    """The pinned `llama-server` for a plan's backend, or None if not present."""
    from . import runtime
    try:
        man = runtime._engines_manifest()
    except Exception:
        return None
    key = f"{_os_key()}/{rp.backend}"
    if key not in (man.get("assets") or {}):
        return None
    root = runtime.rigma_home() / "engines" / man["version"] / rp.backend
    exe = root / ("llama-server.exe" if _os_key() == "windows"
                  else "llama-server")
    return exe if exe.exists() else None


def _os_key() -> str:
    return {"Windows": "windows", "Linux": "linux",
            "Darwin": "darwin"}.get(platform.system(), "linux")


@app.command()
def models():
    """List registry models and whether they fit this machine."""
    reg = Registry.load()
    p = _profile(reg)
    for slug, spec in sorted(reg.models.items()):
        try:
            rp = resolve(p, reg, model_override=slug)
            fit = (f"fits as {rp.gguf.quant} (n_cpu_moe={rp.flags.n_cpu_moe})"
                   if rp.model_slug == slug else "does not fit")
        except Exception:
            fit = "does not fit"
        typer.echo(f"{slug:24} {spec.kind:5} {fit}")


def _detached_argv() -> list[str]:
    """The command a detached child re-runs: this one without --detach, plus
    --no-browser/--yes so it can never prompt into a closed stdin."""
    import sys
    argv = [a for a in sys.argv[1:] if a not in ("--detach", "-d")]
    if "--no-browser" not in argv:
        argv.append("--no-browser")
    if "-y" not in argv and "--yes" not in argv:
        argv.append("--yes")
    exe = [sys.executable, "-m", "rigma"] if not getattr(sys, "frozen", False) \
        else [sys.executable]
    return exe + argv


def _detached_log_path(port: int):
    """Where a detached child's stdout/stderr goes.

    AUDIT F08-5: it used to be DEVNULL, so the child's "port already in use",
    resolve or download error was written nowhere while the parent had already
    claimed success.
    """
    from .runtime import rigma_home
    return rigma_home() / "logs" / f"detached-{port}.log"


def _spawn_detached(port: int, spawn=None) -> None:
    """Re-launch `rigma up` as a background process and return the terminal.
    The child re-runs the same resolution (fast — engine/model already on
    disk) but this time stays foreground inside its own detached session."""
    import subprocess
    argv = _detached_argv()
    log_path = _detached_log_path(port)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if spawn is None:
        spawn = subprocess.Popen
    with open(log_path, "a", encoding="utf-8", errors="replace") as log_f:
        kwargs = {"stdin": subprocess.DEVNULL, "stdout": log_f,
                  "stderr": subprocess.STDOUT}
        if platform.system() == "Windows":
            # DETACHED_PROCESS alone is not enough when the launching shell runs
            # inside a Windows Job Object that kills children on close (many
            # terminals/tools do) — the server dies with the shell. BREAKAWAY_FROM_
            # JOB frees it. Some jobs forbid breakaway, so fall back without it.
            base = subprocess.CREATE_NEW_PROCESS_GROUP | 0x00000008  # DETACHED
            try:
                spawn(argv, creationflags=base | 0x01000000,  # BREAKAWAY_FROM_JOB
                      **kwargs)
            except OSError:
                spawn(argv, creationflags=base, **kwargs)
        else:
            spawn(argv, start_new_session=True, **kwargs)
    typer.echo(f"Rigma is starting in the background on port {port}.")
    typer.echo(f"  UI:    http://127.0.0.1:{port}")
    typer.echo(f"  log:   {log_path}")
    typer.echo("  stop:  rigma stop   ·   status: rigma status")


@app.command(name="list")
def list_local():
    """List models on disk with their size (ollama list parity)."""
    from . import hangar
    out = hangar.list_models()
    any_disk = False
    for m in out["models"]:
        on = [q for q in m["quants"] if q["on_disk"]]
        if m.get("mmproj") and m["mmproj"].get("on_disk"):
            on.append({"quant": "mmproj", "bytes": m["mmproj"]["bytes"]})
        if not on:
            continue
        any_disk = True
        gb = sum(q["bytes"] for q in on) / 2**30
        run = "  ← running" if m["running"] else ""
        tag = "  [custom]" if m["custom"] else ""
        typer.echo(f"{m['slug']:28} {gb:6.1f} GB  "
                   f"{', '.join(q['quant'] for q in on)}{tag}{run}")
    if not any_disk:
        typer.echo("no models downloaded — get one with: rigma up  (or the "
                   "Models tab in the UI)")
    typer.echo(f"\ndisk: {out['disk']['models_gb']} GB models, "
               f"{out['disk']['free_gb']} GB free")


@app.command()
def reprobe(model: str = typer.Argument(
        None, help="Model slug (see `rigma list`); omit for every custom model"),
        offline: bool = typer.Option(
            False, "--offline",
            help="only read files already on disk, never the repo")):
    """Re-read a model's gguf and correct what an older probe got wrong.

    Registry loads heal from files already on disk automatically. This is for
    the case they cannot reach: a model added but never downloaded, still
    carrying the geometry an older probe wrote."""
    from . import hangar
    from .registry import Registry
    slugs = ([model] if model
             else [s for s, m in Registry.load().models.items() if m.custom])
    if not slugs:
        typer.echo("no custom models to re-probe")
        raise typer.Exit(0)
    bad = 0
    for slug in slugs:
        try:
            spec = hangar.reprobe(slug, allow_remote=not offline)
        except hangar.HangarError as e:
            typer.echo(f"{slug:28} {e}")
            bad += 1
            continue
        caps = " ".join(spec.capabilities) or "none"
        typer.echo(f"{slug:28} {spec.full_attn_layers}/{spec.n_layers} layers"
                   + (f" +{spec.mtp_layers} mtp" if spec.mtp_layers else "")
                   + (f", {spec.params / 1e9:.1f}B params" if spec.params else "")
                   + f", caps: {caps}"
                   + ("" if spec.has_template else "  [no chat template]"))
    if bad and len(slugs) == 1:
        raise typer.Exit(1)


@app.command()
def rename(model: str = typer.Argument(..., help="Model slug (see `rigma list`)"),
           new: str = typer.Argument(..., help="what to call it instead")):
    """Rename a custom model, carrying its template and calibration with it.

    A model is keyed by the `general.name` inside its gguf, which some
    quantisers never set — so a real model can land in the library as
    `base-model` with nothing tying it to the repo it came from."""
    from . import hangar
    try:
        spec = hangar.rename_model(model, new)
    except hangar.HangarError as e:
        typer.echo(str(e))
        raise typer.Exit(1)
    typer.echo(f"{model} -> {spec.slug}")


@app.command()
def rm(model: str = typer.Argument(..., help="Model slug (see `rigma list`)"),
       yes: bool = typer.Option(False, "--yes", "-y")):
    """Delete a model's files from disk (ollama rm parity)."""
    from . import hangar
    out = hangar.list_models()
    m = next((x for x in out["models"] if x["slug"] == model), None)
    if m is None:
        typer.echo(f"no such model: {model}  (see `rigma list`)")
        raise typer.Exit(1)
    if m["running"]:
        typer.echo(f"{model} is running — stop or switch first")
        raise typer.Exit(1)
    on = [q for q in m["quants"] if q["on_disk"]]
    if not on:
        typer.echo(f"{model} has no files on disk")
        raise typer.Exit(0)
    gb = sum(q["bytes"] for q in on) / 2**30
    if not yes:
        typer.confirm(f"delete {len(on)} file(s), {gb:.1f} GB, for {model}?",
                      abort=True)
    try:
        if m["custom"]:
            hangar.delete_model(model)
        else:
            for q in on:
                hangar.delete_file(model, q["file"])
            if m.get("mmproj") and m["mmproj"].get("on_disk"):
                hangar.delete_file(model, m["mmproj"]["file"])
    except hangar.HangarError as e:
        typer.echo(str(e))
        raise typer.Exit(1)
    typer.echo(f"deleted {model} ({gb:.1f} GB freed)")


def _engine_error(err) -> str:
    """The human sentence out of an engine error payload.

    llama.cpp sends `{"error": {"message": ...}}` (OpenAI style) and, in older
    builds, a bare string — print whichever it is, never a Python repr.
    """
    if isinstance(err, dict):
        return str(err.get("message") or err)
    return str(err)


def _stream_chat(port: int, history: list[dict], params: dict | None = None) -> str:
    import json as _json

    import httpx

    text = ""
    with httpx.stream("POST", f"http://127.0.0.1:{port}/v1/chat/completions",
                      json={"messages": history, "stream": True, **(params or {})},
                      timeout=600) as r:
        # AUDIT F08-2: the status was never checked and every non-chunk line was
        # skipped, so an error body ("context overflow") and a mid-stream
        # `data: {"error": ...}` chunk ("slot released") both looked exactly like
        # an empty reply — and `chat` saved that empty turn as the answer.
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                continue
            try:
                obj = _json.loads(payload)
            except ValueError:
                continue          # not a chunk we can read; keep the stream
            if not isinstance(obj, dict):
                continue
            if obj.get("error"):
                raise RuntimeError(_engine_error(obj["error"]))
            choices = obj.get("choices")
            if not isinstance(choices, list) or not choices:
                # a 200 that is not a chat chunk is still a failed turn; the old
                # code swallowed it and returned "" as a successful reply.
                raise RuntimeError(f"engine returned no choices: {payload[:200]}")
            first = choices[0]
            delta = first.get("delta") if isinstance(first, dict) else None
            content = delta.get("content") if isinstance(delta, dict) else None
            if content:
                text += content
                typer.echo(content, nl=False)
    typer.echo("")
    return text


def _save_chat_turn(sid: str, turn: list, stored: int, first_line: str,
                    tries: int = 3):
    """Graft this turn onto whatever is stored NOW and write it under the guard.

    AUDIT F2: docs/audit-2026-09-04-full.md — `sessions.save` replaces the whole
    row, so writing back a list this terminal read before the generation started
    destroys everything that landed during it. `reload_and_extend` re-reads and
    appends only this turn's own messages; `base_rev` makes a write that lost
    the race fail loudly instead of winning it.

    Returns the saved session, or None (having said why) when the turn could not
    be written — the session was deleted, or another writer kept winning.
    """
    from . import sessions
    for _ in range(tries):
        merged = sessions.reload_and_extend(sid, turn, since=stored)
        if merged is None:
            typer.echo(f"session {sid} was deleted elsewhere — ending this chat")
            return None
        if merged.get("title") == "New chat":
            merged["title"] = first_line[:40]
        try:
            sessions.save(merged, base_rev=merged[sessions.REV_KEY])
            return merged
        except sessions.StaleWriteError:
            continue      # something landed between the reload and the write
    typer.echo("could not save this turn — the session is being written from "
               "somewhere else. Nothing was overwritten; the reply is above.")
    return None


@app.command()
def chat(session: str = typer.Option(None, "--session",
                                     help="Resume a session by id (ids shown in the UI)")):
    """Chat with the running model in this terminal."""
    from . import sessions
    from . import state as st
    s = st.server_running()
    if s is None:
        typer.echo("not running — start with: rigma up")
        raise typer.Exit(1)
    # AUDIT F15-2: the UI-only record (`rigma up` with no model) has model=""
    # and unloaded=True; without this it looked like a running model, so chat
    # opened a session and the first send died with "model unreachable".
    if s.get("unloaded") and not s.get("model"):
        typer.echo(f"Rigma is up, no model loaded — pick one in the Models page "
                   f"(http://127.0.0.1:{s['public_port']})")
        raise typer.Exit(1)
    created = False
    if session:
        sess = sessions.load(session)
        if sess is None:
            typer.echo(f"no such session: {session}")
            raise typer.Exit(1)
    else:
        sess = sessions.create()
        created = True
    if sess.get("use_rag"):
        typer.echo("note: this session has 'use my documents' on — terminal "
                   "chat replies are ungrounded (use `rigma rag ask`)")
    try:
        default = sessions.default_prompt()
    except Exception:
        default = ""
    preset = None
    try:
        from . import presets as _presets
        preset = _presets.resolve(sess.get("preset_id", ""))
    except Exception:
        pass
    model_defaults = {}
    try:
        from .registry import Registry
        model_defaults = Registry.load().models[s["model"]].default_params
    except Exception:
        pass
    sid = sess["id"]
    typer.echo(f"{s['model']} ({s['quant']}) — session {sid} — "
               f"exit with 'exit' or Ctrl+C")
    while True:
        try:
            q = typer.prompt("you")
        except (typer.Abort, EOFError):
            break
        if q.strip().lower() in ("exit", "quit"):
            break
        # AUDIT F2: docs/audit-2026-09-04-full.md — re-read at the top of every
        # turn. This prompt can sit open for hours while the browser writes into
        # the same session, and the loaded-once snapshot took title, system
        # prompt, notes, params, digest and archive down with the messages. The
        # legacy per-chat JSON files froze at the SQLite migration, so there was
        # nothing to recover from. serve.py has reloaded before saving since the
        # same bug cost it minutes; here the window is an evening.
        fresh = sessions.load(sid)
        if fresh is None:
            typer.echo(f"session {sid} was deleted elsewhere — ending this chat")
            break
        sess = fresh
        stored = len(sess["messages"])
        turn = list(sess["messages"]) + [{"role": "user", "content": q}]
        try:
            sending = {**sess, "messages": turn}
            reply = _stream_chat(s["public_port"],
                                 sessions.build_messages(sending, default,
                                                         preset),
                                 sessions.effective_params(sending, preset,
                                                           model_defaults))
        except Exception as e:
            # Nothing has been written yet. The save used to happen BEFORE this
            # call, so an unreachable engine landed the stale snapshot anyway,
            # and the handler then popped the user turn and landed it a second
            # time. A turn that never got an answer is a turn that never was.
            typer.echo(f"\nmodel unreachable: {e} — check `rigma status`")
            continue
        turn.append({"role": "assistant", "content": reply})
        saved = _save_chat_turn(sid, turn, stored, q)
        if saved is None:
            break
        sess = saved
    # AUDIT F2: docs/audit-2026-09-04-full.md — tidying away an unused new chat
    # has to ask the STORE, not `sess`. On the lost-race break above, `sess` is
    # the snapshot this loop read before the turn; deleting on it destroys what
    # the writer that won had just put there — the prose F2 exists to protect.
    if created:
        final = sessions.load(sid)
        if final is not None and not final.get("messages"):
            sessions.delete(sid)


@app.command()
def status():
    """Is Rigma running, and what is it serving?"""
    from . import state as st
    s = st.server_running()
    if s is None:
        typer.echo("not running  (start with: rigma up)")
        raise typer.Exit(0)
    # AUDIT F15-2: "a state record exists" is not "a model is loaded". The
    # UI-only record has model="" and unloaded=True, and printing
    # "running:  ()" for it read as a broken install.
    if s.get("unloaded") and not s.get("model"):
        typer.echo(f"Rigma is up, no model loaded — pick one in the Models page "
                   f"(http://127.0.0.1:{s['public_port']})")
        typer.echo("stop with: rigma stop")
        raise typer.Exit(0)
    up_min = (time.time() - s["started_at"]) / 60
    # R3-VLLM-4: a vLLM launch has NO quant — it serves HF safetensors, not a
    # quantised GGUF — so the old line printed `running: Qwen/Qwen3-8B ()  up 3
    # min`, an empty pair of brackets where the one fact that explains why they
    # are empty belongs. Name the engine instead.
    _eng = str(s.get("engine") or "")
    if _eng == "vllm":
        typer.echo(f"running: {s['model']} (vLLM)  up {up_min:.0f} min")
    elif s.get("quant"):
        typer.echo(f"running: {s['model']} ({s['quant']})  up {up_min:.0f} min")
    else:
        # no engine recorded and no quant: do not assert an engine nobody wrote
        typer.echo(f"running: {s['model']}  up {up_min:.0f} min")
    typer.echo(f"chat UI:  http://127.0.0.1:{s['public_port']}")
    typer.echo(f"OpenAI:   http://127.0.0.1:{s['public_port']}/v1")
    typer.echo("stop with: rigma stop")


@app.command()
def bench(prompt_tokens: int = typer.Option(2048, "--prompt-tokens"),
          gen_tokens: int = typer.Option(128, "--gen-tokens"),
          depth: int = typer.Option(None, "--depth",
                                    help="Fill the context window to this many "
                                         "tokens before measuring, so the number "
                                         "describes a window that deep "
                                         "(default: the prompt is the window)"),
          evidence: str = typer.Option(None, "--evidence",
                                       help="Write registry-format evidence JSON here")):
    """Measure real prefill/generation speed of the running server."""
    import datetime
    import json as _json
    from pathlib import Path

    import httpx

    from . import state as st
    from .bench import calibration_path, run_bench, save_calibration, verdict

    s = st.server_running()
    if s is None:
        typer.echo("not running — start with: rigma up")
        raise typer.Exit(1)
    typer.echo(f"benchmarking {s['model']} ({s['quant']}) ...")
    # AUDIT F08-8: run_bench raises HTTPStatusError/ConnectError, and
    # server_running() returns the UI-only record (unloaded=True) for a Rigma
    # with no engine at all — so this reached the user as a multi-frame httpx
    # traceback instead of "the engine is not answering". RuntimeError covers
    # the no-timings case 08-7 raises.
    try:
        r = run_bench(s["public_port"], prompt_tokens, gen_tokens,
                      depth=depth, ctx=s.get("ctx") or None)
    except (httpx.HTTPError, RuntimeError) as e:
        typer.echo(f"benchmark failed: {e}")
        raise typer.Exit(1) from e
    # D1/S3: say how deep the window actually was — a number taken at depth 0
    # says nothing about a filled window, and llama.cpp only attends over
    # occupied cells.
    window = f", window {r.depth:,} deep" if r.depth else ""
    if r.ctx:
        window += f", ctx {r.ctx:,}"
    typer.echo(f"prefill: {r.pp_tps:.0f} t/s   gen: {r.tg_tps:.1f} t/s "
               f"({r.prompt_tokens}-token prompt{window})")
    reg = Registry.load()
    combo_expected = None
    for c in reg.combos.values():
        if c.model == s["model"] and c.quant == s["quant"] and c.expected:
            combo_expected = c.expected
            break
    typer.echo(verdict(r, combo_expected))
    from .bench import calibration_key, current_identity
    _be = s.get("backend", "unknown")
    from .server_ops import engine_identity_of
    _bin = (s.get("engine_binary") or {}).get("path") or ""
    save_calibration(calibration_key(s["model"], s["quant"], _be),
                     r.as_measured(), identity=current_identity(_be),
                     engine=engine_identity_of(_bin) if _bin else "")
    # AUDIT F15-7: `~` is POSIX shorthand — Explorer and cmd do not expand it.
    # Print the path the file was actually written to.
    typer.echo(f"recorded to {calibration_path()}")
    if evidence:
        from .runtime import _engines_manifest
        payload = {"combo": f"{s['model']} {s['quant']}",
                   "date": datetime.date.today().isoformat(),
                   "llamacpp": _engines_manifest()["version"],
                   "os": platform.system().lower(),
                   "measured": r.as_measured()}
        Path(evidence).parent.mkdir(parents=True, exist_ok=True)
        Path(evidence).write_text(_json.dumps(payload, indent=2), encoding="utf-8")
        typer.echo(f"evidence written -> {evidence}")


@app.command()
def sweep(use_case: str = typer.Option("general", "--use-case"),
          model: str = typer.Option(None, "--model"),
          port: int = typer.Option(11601, "--port",
                                   help="Scratch port for the trial engine — "
                                        "NOT your live server"),
          prompt_tokens: int = typer.Option(2048, "--prompt-tokens"),
          gen_tokens: int = typer.Option(96, "--gen-tokens"),
          depth: int = typer.Option(None, "--depth",
                                    help="Fill each trial's context window to "
                                         "this many tokens before measuring — a "
                                         "placement that only wins on a "
                                         "near-empty window can lose on a "
                                         "filled one")):
    """A/B every speedup on THIS machine and save the winner to calibration.

    Launches a throwaway engine on a scratch port (default 11601) and measures
    baseline vs FA-off, quantized KV, big prefill batch, coopmat-off, and (for
    MoE) graphics-queue / lighter offload. The fastest config is written to
    Rigma's calibration store (see `rigma bench`), which `rigma up` then applies
    automatically. Your running server is never touched."""
    from . import runtime
    from .bench import run_sweep

    reg = Registry.load()
    p = _profile(reg)
    try:
        rp = resolve(p, reg, use_case=use_case, model_override=model)
    except ResolveError as e:
        typer.echo(str(e))
        raise typer.Exit(1) from None
    os_name = {"Windows": "windows", "Linux": "linux",
               "Darwin": "darwin"}[platform.system()]
    typer.echo(f"sweeping {rp.model_slug} {rp.gguf.quant} on {rp.backend} "
               f"(scratch engine on :{port}, live server untouched)")
    # R3-ENG-3: the sweep must measure the engine that would actually serve this model,
    # or it reports throughput for a binary the user will never run. C3: it must also
    # freeze that binary's fork identity onto the plan HERE, so the argv built inside
    # the sweep carries a fork-only flag only when the swept binary really is the fork.
    from .server_ops import engine_binary_for_plan as _engine_binary_for_plan
    exe, _eb = _engine_binary_for_plan(rp, os_name)
    model_path = runtime.ensure_model(rp.gguf)
    rows = run_sweep(rp, exe, model_path, port=port,
                     prompt_tokens=prompt_tokens, gen_tokens=gen_tokens,
                     depth=depth,
                     progress=lambda label: typer.echo(f"  trying {label} ..."))
    # D1/S3: the window the rows describe. Without a depth the rows measure a
    # near-empty window at whatever ctx was resolved, which is not the same
    # machine state as a filled one.
    typer.echo(f"\n  window: {prompt_tokens:,} tokens"
               + (f", filled to {depth:,}" if depth else "")
               + f", ctx {rp.flags.ctx:,}")
    typer.echo("  config             gen t/s   prefill t/s")
    typer.echo("  " + "-" * 40)
    for r in rows:
        mark = "" if r["ok"] else "  (failed)"
        typer.echo(f"  {r['label']:<18} {r['tg_tps']:>6.1f}   "
                   f"{r['pp_tps']:>8.0f}{mark}")
    # ask bench what it crowned rather than recomputing. The old line here used
    # its own rule (fastest row WITH flags, no speculation margin gate), so this
    # could announce a winner that calibration.json does not contain.
    from .bench import crowned_row
    best = crowned_row(rows)
    if best and best["flags"]:
        typer.echo(f"\nwinner: {best['label']} {best['flags']} "
                   f"-> saved to calibration; `rigma up` will use it")
    else:
        typer.echo("\nbaseline stays best — no override saved")


@app.command()
def unload():
    """Stop the engine to free VRAM/RAM. The UI stays up for reload."""
    from . import server_ops
    try:
        s = server_ops.perform_unload()
    except RuntimeError as e:
        typer.echo(str(e))
        raise typer.Exit(1)
    typer.echo(f"unloaded {s['model']} — VRAM/RAM freed. Reload with "
               f"`rigma load` or from the UI (⚙ → Server).")


@app.command()
def load():
    """Relaunch the model that was unloaded."""
    from . import server_ops
    try:
        s = server_ops.perform_load()
    except RuntimeError as e:
        typer.echo(str(e))
        raise typer.Exit(1)
    typer.echo(f"loaded {s['model']} ({s['quant']}) at ctx {s.get('ctx', 0)}")


@app.command()
def recalibrate(model: str = typer.Option(None, "--model",
                                          help="Forget one model's tune so it "
                                               "re-optimizes on next load"),
                all: bool = typer.Option(False, "--all",
                                         help="Wipe every stored tune"),
                yes: bool = typer.Option(False, "--yes", "-y",
                                         help="Skip the confirmation for --all")):
    """Reset or redo hardware tuning. No args re-optimizes the RUNNING model now
    (unload -> quick sweep -> relaunch the fresh winner). The sweep always
    includes baseline, so a re-tune can only match or beat plain defaults."""
    from .atomicio import atomic_write_json
    from .bench import calibration_path, load_calibration, reset_all_calibration
    if all:
        # R3-CLI-3: `--all` destroyed every measurement on the machine with no
        # confirmation and no way back. The tunes are not reconstructible from
        # anything else — each one is the result of a sweep that takes minutes per
        # model — and `--all` is the same shape of command that wipes a store, so
        # it asks first, like the rest of the destructive verbs here. `--yes`
        # skips it for a script, which is the existing convention.
        cal = load_calibration()
        if not yes and cal:
            typer.echo(f"this clears {len(cal)} stored tune(s) for EVERY model on "
                       f"this machine. They are re-measured only by running the "
                       f"sweep again.")
            typer.confirm("clear them all?", abort=True)
        n = reset_all_calibration()
        typer.echo(f"cleared {n} tune(s) — each model re-optimizes on next load")
        return
    if model:
        cal = load_calibration()
        gone = [k for k in list(cal) if k.startswith(model + ":")]
        for k in gone:
            del cal[k]
        # R3-CLI-4: this was a bare `write_text`, so a crash mid-write left a
        # truncated calibration.json — which loads as {} and destroys every other
        # model's measurement on the next save. Same store the atomic writer was
        # added for; this call site was missed.
        atomic_write_json(calibration_path(), cal, indent=2)
        typer.echo(f"cleared {len(gone)} tune(s) for {model} — "
                   f"re-optimizes on next load")
        return
    from . import server_ops
    from . import state as st
    if st.read_state() is None:
        typer.echo("not running — load a model first, or pass --model X / --all")
        raise typer.Exit(1)
    typer.echo("re-optimizing the running model (unloads, tunes, relaunches; "
               "takes a few minutes)...")
    try:
        s = server_ops.perform_recalibrate()
    except RuntimeError as e:
        typer.echo(str(e))
        raise typer.Exit(1)
    typer.echo(f"done — {s['model']} ({s['quant']}) relaunched with the fresh "
               f"config")


@app.command()
def stop():
    """Stop the running model server and UI."""
    from . import state as st
    s = st.read_state()
    if s is None:
        # R3-ORPHAN: "not running" was not always true. When `rigma up` is
        # killed hard its `finally` never runs, so the engine it started keeps
        # the port while the record it would have been stopped by is gone. The
        # user is then told "not running" while a model sits in VRAM, and the
        # only way out is Task Manager. Look for Rigma's OWN engine before
        # believing the absent record.
        from . import orphan
        # 11500 is the default UI port and therefore the default engine port
        # (port - 1); a session started with --port elsewhere is not findable
        # without a record, and saying so is better than guessing.
        _found = orphan.find_engines(11499)
        if len(_found) == 1:
            _pid, _props = _found[0]
            typer.echo("no state file, but " + orphan.describe(11499, _pid,
                                                               _props))
            _exe = ""
            try:
                import psutil
                _exe = psutil.Process(_pid).exe() or ""
            except Exception:
                _exe = ""
            _rec = orphan.record_from_props(_props, _pid, _exe, 11500)
            # kv_fp empty for the same reason as `_adopt_or_refuse`: the launch
            # that computed it is gone, and a wrong fingerprint is worse than
            # none. This record exists to be STOPPED, not to restore a cache.
            st.write_state(_rec["model_slug"], _rec["quant"], 11500,
                           engine_pid=_pid, ui_pid=-1,
                           backend=_rec["backend"], ctx=_rec["ctx"],
                           gguf=_rec["gguf"], kv_fp="", engine=_rec["engine"])
            s = st.read_state()
        elif len(_found) > 1:
            typer.echo("several Rigma engines are listening on 11499 — "
                       "stopping none of them; use `rigma status` or stop the "
                       "one you mean by pid")
            for _pid, _props in _found:
                typer.echo("        " + orphan.describe(11499, _pid, _props))
            raise typer.Exit(1)
        if s is None:
            typer.echo("not running")
            raise typer.Exit(0)
    killed = [key for key in ("engine_pid", "ui_pid") if st.kill_recorded(s, key)]
    from . import rag as _rag
    _rag.stop_sidecar()
    st.clear_state()
    # AUDIT F08-1: this used to print "stopped" unconditionally, so a record
    # whose pid had been recycled read as a successful stop while the process
    # it now named was left running — or, before the identity check, killed.
    if killed:
        typer.echo("stopped")
    else:
        # The message was already honest; the EXIT CODE was not. A caller that
        # only reads the status could not tell a stop that happened from a stop
        # that found nothing to stop — `rigma stop && rigma up` walked past it.
        typer.echo("stale state — nothing was killed")
        raise typer.Exit(1)


def _adopt_or_refuse(port: int, reattach: bool, dry_run: bool) -> None:
    """The port check, plus the one case the old sentence got wrong.

    R3-ORPHAN: when `rigma up`'s `finally` is skipped — terminal closed, crash,
    power event — the llama-server it started keeps the INFERENCE port (`port - 1`)
    and `state.json`, which that same process writes, can be gone. The next
    `rigma up` then sees a listener it does not recognise and says "free it or pass
    a different --port" about a process that is Rigma's own, holding a loaded model
    and the VRAM that goes with it. `rigma stop` meanwhile answers "not running",
    because there is no record to read.

    With `--reattach`, an engine that IS Rigma's own — its binary, out of Rigma's
    engines directory, answering /health — is adopted: a state record is
    reconstructed from what the engine itself reports, and the caller goes on to
    serve the UI against the model that is already loaded. Without it the refusal
    stands, but it now names what is actually there and the command that adopts it,
    because "free the port" is not advice a user can act on when the port holds
    their own model.

    Never adopted: a listener whose binary is not under Rigma's engines directory,
    or one that does not answer /health. Both fall through to the old refusal.

    The UI port is checked FIRST, and the holder sentence names the port that is
    actually held — the first version of this compared the held port to the UI port
    and so never recognised the inference-port holder, which is the only one that
    can be an engine. The test that drove the real listener caught it.
    """
    from . import orphan
    from . import state as st

    for needed in (port, port - 1):
        holder = _port_holder(needed)
        if not holder:
            continue
        pid = _listening_pid(needed)
        mine = bool(pid) and needed == port - 1 and orphan.is_rigma_engine(pid)
        if not mine:
            typer.echo(f"port {needed} is already in use{holder} — "
                       f"free it or pass a different --port")
            raise typer.Exit(1)
        if reattach:
            props = orphan.engine_props(needed)
            if not props:
                typer.echo(f"port {needed} is already in use{holder} — that pid "
                           f"runs Rigma's engine but is not answering /health, so "
                           f"it is not safe to adopt")
                raise typer.Exit(1)
            exe = ""
            try:
                import psutil
                exe = psutil.Process(pid).exe() or ""
            except Exception:
                exe = ""
            rec = orphan.record_from_props(props, pid, exe, port)
            # kv_fp stays EMPTY, explicitly and for the same reason the vLLM
            # path leaves it empty: it keys llama.cpp's slot cache, and it is
            # a hash of FOURTEEN launch fields (ctx, cache_type_k/v, ngl,
            # n_cpu_moe, spec_type, spec_n_max, flash_attn, ...). An adopted
            # engine was launched by a process that is gone, and /props reports
            # the window but not the rest, so any value computed here would be a
            # DIFFERENT hash than the one the original launch recorded — which is
            # worse than none: a cache restored under a mismatched fingerprint
            # generates fluent text from a history that never happened. Empty
            # disables save and restore, and the user is told so below.
            st.write_state(rec["model_slug"], rec["quant"], port,
                           engine_pid=pid, ui_pid=-1, backend=rec["backend"],
                           ctx=rec["ctx"], gguf=rec["gguf"], kv_fp="",
                           engine=rec["engine"])
            typer.echo(f"reattached to {orphan.describe(needed, pid, props)}")
            typer.echo("        the UI will stop this engine when it exits, as if "
                       "it had started it")
            typer.echo("        prompt caching is OFF for this session: the "
                       "launch that would key the cache is gone")
            return
        typer.echo(f"port {needed} is already in use{holder}")
        typer.echo("        that is RIGMA'S OWN engine from an earlier session — "
                   "its UI died before it could stop it")
        typer.echo("        rigma up --reattach   brings the UI back to the model "
                   "it already has loaded")
        typer.echo("        rigma stop            stops it (it is Rigma's, and "
                   "Rigma can identify it)")
        raise typer.Exit(1)


def _serve_or_exit(port: int, host: str = "127.0.0.1") -> None:
    """Serve the UI, turning a lost bind race into the pre-check's own message.

    AUDIT F16-3: `_port_holder` is a check-then-bind (TOCTOU). If another
    process takes the port between that check and uvicorn's bind, `uvicorn.run`
    raises OSError ("address already in use") or SystemExit, and neither the
    command nor the `finally` blocks caught it — typer's default handler printed
    a raw traceback where the pre-check already knew how to say
    "port N is already in use — free it or pass a different --port".
    """
    from . import serve
    try:
        serve.run_ui(port, port - 1, host)
    except (OSError, SystemExit) as e:
        typer.echo(f"port {port} is already in use — free it or pass a "
                   f"different --port")
        raise typer.Exit(1) from e


def _open_when_listening(port: int, url: str, timeout: float = 180.0):
    """Open `url` in a browser once 127.0.0.1:port accepts a connection.

    AUDIT F16-2: `webbrowser.open` ran BEFORE `serve.run_ui`, so on a cold start
    (uvicorn imports FastAPI, builds the app and binds after the browser already
    had the URL) the first navigation could race the bind and show "can't reach
    this site" — on the very first impression. The wait runs in a daemon thread
    so the caller can start the server immediately; `--no-browser` still skips
    this entirely.

    R3 09-7: the deadline was 15 s and reaching it was SILENT — no browser, no
    message, no retry. Measured: it returned after 0.62 s for a 0.5 s deadline
    with nothing printed, while `up` had already told the user "chat UI: http://…".
    15 s is also shorter than the case this helper exists for: a cold start is
    uvicorn importing FastAPI, building the app, and spawning a 13 GB model load,
    so the automatic open failed exactly when the user was most likely to be
    waiting for it. The deadline now outlasts a real cold start, and reaching it
    says so.

    The thread is a daemon, so Ctrl+C at the terminal ends it; a message written
    from it during interpreter shutdown is a torn line at worst, which is a better
    trade than the silence it replaces.
    """
    import threading

    def _wait() -> None:
        import socket
        import sys
        import time
        import webbrowser
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    webbrowser.open(url)
                    return
            except OSError:
                time.sleep(0.1)
        # stderr, so a scripted caller reading stdout is not confused by this
        print(f"the UI did not come up within {timeout:g}s — open {url} yourself",
              file=sys.stderr)

    t = threading.Thread(target=_wait, name="rigma-open-browser", daemon=True)
    t.start()
    return t


def _wants_vision(spec) -> bool:
    """This model's own opinion about its vision projector.

    True unless the model pinned `vision: false` — LaunchDefaults keeps None
    (no opinion) distinct from False (deliberately text-only) precisely so a
    relaunch cannot reload a projector the user turned off.
    """
    return getattr(getattr(spec, "launch", None), "vision", None) is not False


def _launch_extra(cand, reg: Registry, mmproj_path=None) -> list[str]:
    """The flags a launch adds on top of the plan's own args.

    AUDIT F15-3: the vision projector and a repaired chat template used to be
    built inline in the launch loop, so `--dry-run` (which printed only
    `plan.server_args`) omitted them. `mmproj_path` is the downloaded projector
    when the caller already has it; the dry-run preview passes nothing and gets
    the deterministic path `ensure_model` returns.
    """
    from . import runtime
    spec = reg.models.get(cand.model_slug)
    extra: list[str] = []
    if spec is not None and spec.mmproj is not None and _wants_vision(spec):
        extra += ["--mmproj", str(mmproj_path
                                  or runtime.rigma_home() / "models"
                                  / spec.mmproj.file)]
    tmpl = runtime.rigma_home() / "templates" / f"{cand.model_slug}.jinja"
    if tmpl.is_file():
        # repaired-template override, same rule as server_ops.switch_model.
        # Live-verify 2026-07-20 caught the asymmetry: a model whose fixed
        # template sat in ~/.rigma/templates booted through `up` with its
        # BROKEN embedded template, because only the switch path looked.
        extra += ["--chat-template-file", str(tmpl)]
    return extra


def _launch_argv(cand, reg: Registry, port: int, model_label="<model>") -> list[str]:
    """The exact argv `rigma up` will launch — the single preview/launch source."""
    from . import runtime
    return runtime.server_argv("llama-server", cand, model_label, port,
                               _launch_extra(cand, reg))


def _spec_verdict(rp, *, engine_exe: str = "") -> tuple[str, str]:
    """(refusal, warning) for the plan's speculative mode; both empty when fine.

    A REFUSAL is only ever something the engine is documented to fail on, never
    a policy Rigma invented:

      * the engine build does not accept the `--spec-type` at all — on mainline
        b9867 that is `draft-dspark`, which is an argparse exit, not a fallback;
      * the build accepts the type but its LOADER cannot read the file (DFlash2
        on a build that predates PR #27342; a DSpark gguf from the other
        lineage);
      * the file does not carry the draft head the mode names — asking for
        `draft-mtp` or a DFlash-family head the file lacks is a Vulkan driver
        reset rather than an error, which is why this check exists.

    A WARNING is everything Rigma could not establish: no engine binary to ask,
    a draft given as a HuggingFace repo (the engine downloads it, so its tensors
    cannot be read here), or a mode that is right but imprecise. A tuning flag
    the build does not advertise is DROPPED with a word, not sent and not
    refused: the launch is still correct without it, and an unknown argument
    would kill it after the download.
    """
    from . import hangar
    from . import spec_decode

    mode = rp.flags.spec_type
    if not mode or mode == spec_decode.NONE:
        return "", ""
    caps = None
    if engine_exe:
        caps = spec_decode.probe_llamacpp(engine_exe)
    sup = spec_decode.support(mode, "llamacpp", caps)
    if sup.supported is False:
        return sup.reason, ""
    warn = ""
    if sup.supported is None:
        warn = sup.reason
    elif sup.caveat:
        warn = sup.caveat

    if mode in spec_decode.TARGET_HEAD:
        has = hangar.file_has_mtp(rp.gguf)
        if has is None and hangar.models_dir().joinpath(rp.gguf.file).is_file():
            # (REVIEW-2026-11 specdecode-1) On disk but unreadable is not "not
            # downloaded yet": there is nothing left to wait for, and launching
            # draft-mtp on a file whose tensors were never read is the Vulkan
            # driver reset this gate exists to prevent.
            return (f"{mode} needs {rp.gguf.file} to carry the MTP tensors, "
                    "and Rigma could not read them from the file — draft-mtp "
                    "would reset the GPU driver rather than fail cleanly"), warn
        if has is None:
            # The launch loop asks again once `ensure_model` has the file.
            warn = (f"{warn}; " if warn else "") + (
                f"{mode} is unverified: {rp.gguf.file} is not on disk yet, so "
                "its draft tensors cannot be read")
        elif has is False:
            return spec_decode.head_mismatch(mode, None, target=True), warn
    elif mode in spec_decode.NEEDS_DRAFT_FILE:
        if not rp.flags.spec_draft:
            return (f"{mode} needs a draft model: pass --spec-draft "
                    "<file.gguf> (or <user/model> for the engine to fetch)"), warn
        shape = spec_decode.draft_shape(rp.flags.spec_draft)
        path = hangar.resolve_draft_file(rp.flags.spec_draft)
        if path is None:
            if shape == "hf":
                warn = warn or (f"the draft {rp.flags.spec_draft} is a "
                                "HuggingFace id, so its tensors cannot be "
                                "checked before the engine downloads it")
            else:
                return (f"the draft file {rp.flags.spec_draft} is not on disk "
                        "(checked as given and under Rigma's models directory)"), warn
        else:
            head = hangar.draft_head_of_file(path)
            bad = spec_decode.head_mismatch(mode, head)
            if bad:
                return bad, warn
            lineage = spec_decode.artifact_lineage_ok(mode, head, caps)
            if lineage:
                return lineage, warn
            note = spec_decode.variant_note(mode, head)
            if note:
                warn = f"{warn}; {note}" if warn else note

    if rp.flags.spec_conf_min > 0 and mode != spec_decode.DRAFT_DSPARK:
        note = (f"--spec-conf-min is a DSpark lever; {mode} ignores it")
        warn = f"{warn}; {note}" if warn else note
    if rp.flags.spec_draft and mode not in spec_decode.NEEDS_DRAFT_FILE:
        # MTP drafts from the target's own heads and the n-gram modes draft from
        # the context, so `-md` here would load a model nothing uses.
        note = (f"{mode} drafts without a separate model, so the draft "
                f"{rp.flags.spec_draft} was not loaded")
        warn = f"{warn}; {note}" if warn else note

    # A flag this build does not advertise would reach argparse and kill the
    # launch — after the download, with a message about an unknown argument.
    # Measured: `--spec-draft-conf-min` is absent from BOTH builds installed on
    # this machine, while `--spec-draft-p-min` is present in both. An unprobed
    # binary reports nothing, so nothing is dropped on a guess.
    for what, flag in spec_decode.unadvertised_flags(
            caps, draft=rp.flags.spec_draft, conf_min=rp.flags.spec_conf_min,
            p_min=rp.flags.spec_p_min):
        if what == "spec_draft_hf":
            return (f"this engine build has no {flag}, so it cannot fetch "
                    f"{rp.flags.spec_draft} itself — download the draft gguf and "
                    "pass --spec-draft <path to it>"), warn
        note = (f"this engine build has no {flag}, so that setting was dropped "
                "rather than sent as an unknown argument")
        if what == "spec_conf_min":
            rp.flags = rp.flags.model_copy(update={"spec_conf_min": 0.0})
        elif what == "spec_p_min":
            rp.flags = rp.flags.model_copy(update={"spec_p_min": 0.0})
        warn = f"{warn}; {note}" if warn else note
    return "", warn


@app.command()
def up(use_case: str = typer.Option("general", "--use-case"),
       model: str = typer.Option(None, "--model"),
       yes: bool = typer.Option(False, "--yes", "-y"),
       dry_run: bool = typer.Option(False, "--dry-run"),
       verify: bool = typer.Option(
           False, "--verify",
           help="Before launching, ask the engine what the plan will actually "
                "use and compare it with Rigma's own estimate"),
       refuse: bool = typer.Option(
           False, "--refuse",
           help="With --verify, refuse to launch when the engine cannot load "
                "the model or the plan provably does not fit"),
       port: int = typer.Option(11500, "--port"),
       no_browser: bool = typer.Option(False, "--no-browser"),
       host: str = typer.Option(
           "127.0.0.1", "--host",
           help="Interface the UI listens on. Loopback by default, which is "
                "what a desktop wants; a CONTAINER needs 0.0.0.0 because "
                "Runpod's proxy cannot reach 127.0.0.1 (deploy/runpod/), and "
                "0.0.0.0 also means anything that can route here. The engine "
                "is unaffected — llama-server stays on loopback either way."),
       ctx: int = typer.Option(None, "--ctx",
                               help="Context size override (clamped to the "
                                    "model's native window)"),
       reasoning: str = typer.Option(None, "--reasoning",
                                     help="Reasoning/thinking: on|off|auto"),
       reasoning_budget: int = typer.Option(
           None, "--reasoning-budget",
           help="Max thinking tokens per turn (0 = end thinking "
                "immediately, -1 = unlimited)"),
       reasoning_effort: str = typer.Option(
           None, "--reasoning-effort",
           help="Launch-level reasoning effort for the chat template: "
                "default|minimal|low|medium|high|xhigh|max. PrismML fork only "
                "— omitted on the pinned mainline engine, which has no such "
                "flag, and on any engine that has not been chosen yet"),
       ctx_checkpoints: int = typer.Option(
           None, "--ctx-checkpoints",
           help="Max context checkpoints per slot on a hybrid/recurrent model "
                "(0 disables; unset keeps the engine default of 32). More "
                "checkpoints buy cheaper rewinds at a memory cost"),
       fa: str = typer.Option(None, "--fa",
                              help="FlashAttention: on|off|auto"),
       spec: str = typer.Option(None, "--spec",
                                help="Speculative decoding: none|draft-mtp|"
                                     "draft-dflash|draft-dflash2|draft-dspark|"
                                     "draft-eagle3|ngram-* (see `rigma plan "
                                     "--explain`; a mode the chosen engine "
                                     "cannot serve is refused, not ignored)"),
       spec_draft: str = typer.Option(
           None, "--spec-draft",
           help="The draft artefact for the draft-model modes (DFlash, DFlash2, "
                "DSpark, EAGLE-3): a .gguf path, or user/model[:quant] for the "
                "engine to fetch. Verified against the mode before launch."),
       spec_conf_min: float = typer.Option(
           None, "--spec-conf-min",
           help="DSpark only: truncate each drafted block at the first position "
                "whose predicted acceptance is below P (0 = off, the engine "
                "default)."),
       spec_n_max: int = typer.Option(
           None, "--spec-n-max",
           help="How many tokens to draft per step (engine default 3; upstream's "
                "own examples use 15 for DFlash and 7 for DSpark, and llama.cpp "
                "clamps it to the draft model's trained block size)."),
       spec_p_min: float = typer.Option(
           None, "--spec-p-min",
           help="Draft-model modes: floor the draft's per-position probability at "
                "P (0 = off). This is the DFlash-family lever upstream added in "
                "PR #25246 and the one both pinned builds actually have."),
       batch: int = typer.Option(
           None, "--batch",
           help="Logical batch (-b) for prompt processing. Unset keeps the "
                "engine default (2048) or the model's stored value"),
       ubatch: int = typer.Option(
           None, "--ubatch",
           help="Physical batch (-ub). llama.cpp sizes its compute buffer from "
                "this, so the fit is re-run and the ubatch is charged; unset "
                "keeps the engine default (512) or the model's stored value"),
       ngl: int = typer.Option(
           None, "--ngl",
           help="GPU layers (-ngl), as a CAP: clamped down to what fits at the "
                "chosen ctx/cache and reported. -1 = no opinion"),
       detach: bool = typer.Option(False, "--detach", "-d",
                                   help="Run in the background; the terminal "
                                        "returns and Rigma keeps serving"),
       reattach: bool = typer.Option(
           False, "--reattach",
           help="If Rigma's own engine from a previous session is still "
                "serving on the port (its UI died before it could stop it), "
                "adopt it and bring the UI back rather than refusing"),
       no_calibrate: bool = typer.Option(False, "--no-calibrate",
                                         help="Skip the one-time first-load "
                                              "hardware auto-tune"),
       engine: str = typer.Option(
           None, "--engine",
           help="Engine runtime: llamacpp (default) or vllm. NOTE this is not "
                "--backend: --backend picks llama.cpp's COMPUTE backend "
                "(vulkan/rocm/cuda/cpu), --engine picks the engine itself. "
                "vLLM is refused with a reason on a machine that cannot run it."),
       ):
    """Start Rigma: probe -> resolve -> download -> serve chat UI."""
    import os

    from . import engines as _engines
    from . import runtime
    from . import state as st

    # R3-CLI-2: refuse an unusable port up front, with a sentence that names the
    # range. The conflict check below iterates `(port, port - 1)`, so 0 and
    # >65535 asked about port -1 / 69999 and died on an uncaught OverflowError
    # from `bind` — a traceback where every neighbouring option gets a message.
    if not 1 <= port <= 65535:
        typer.echo(f"--port {port} is not a usable port number (1-65535).")
        raise typer.Exit(2)

    # A5c: the refuse lever is checked HERE, before any download or probe, so a
    # `--refuse` that cannot do anything fails fast rather than after work.
    _require_verify_for_refuse(refuse, verify)

    # R3-VLLM-4: THE ENGINE RUNTIME IS CHOSEN HERE, and refused rather than
    # fallen back from.
    #
    # `detect_engine_runtime` already knew the answer but nothing called it, so
    # `--engine vllm` could not be expressed at all: vLLM was specified,
    # documented and diagnosable, but unreachable. Worse, its designed behaviour
    # is to FALL BACK to llama.cpp with the reason recorded — correct for a stored
    # preference, wrong for a command line. Someone who types `--engine vllm` and
    # gets a working UI has been told vLLM works. So: an explicit request that
    # cannot be honoured is an ERROR, and the engine verdict says what to do
    # instead. A stored preference keeps the fallback behaviour.
    _want = (engine or "").strip().lower()
    if _want and _want not in _engines.ENGINE_RUNTIMES:
        typer.echo(f"unknown engine runtime {engine!r}: must be one of "
                   f"{', '.join(_engines.ENGINE_RUNTIMES)} "
                   f"(this is --engine, not --backend)")
        raise typer.Exit(2)
    _decision = _engines.detect_engine_runtime(_want or None)
    if _want == _engines.VLLM and _decision.runtime != _engines.VLLM:
        typer.echo("vLLM was requested but cannot run on this machine, so "
                   "Rigma will not start llama.cpp in its place:")
        # The verdict's own sentence, not `_decision.reason`: that one is written
        # for the FALLBACK case and reads "…so llama.cpp is used instead", which
        # contradicts a message whose whole point is that it will not be. The
        # availability reason says the same thing without the contradiction.
        _why = (_decision.availability.reason if _decision.availability
                else _decision.reason)
        typer.echo(f"  {_why}")
        typer.echo("  llama.cpp is what works here: `rigma up --engine "
                   "llamacpp`, or drop --engine entirely.")
        raise typer.Exit(1)

    if st.server_running():
        typer.echo("already running — see: rigma status   (or: rigma stop)")
        raise typer.Exit(1)

    reg = Registry.load()

    # UI-only: `rigma up` with no --model just starts Rigma. You pick a model
    # later in the UI (Models tab / Bazaar), which downloads, tunes, and loads
    # it on demand. Pass --model <slug> to load one straight away instead.
    if model is None:
        if dry_run:                              # dry-run never touches ports
            typer.echo(f"would start Rigma (no model) on :{port}")
            raise typer.Exit(0)
        _adopt_or_refuse(port, reattach, dry_run)
        # AUDIT F08-5: detaching used to happen ABOVE the port check, so the
        # parent claimed success (and exited 0) before the child could discover
        # the port was taken — and the child's error went to DEVNULL.
        if detach:
            _spawn_detached(port)
            raise typer.Exit(0)
        # A UI-only `up` used to write an empty record unconditionally, and that
        # is how the UI came to say "no model loaded" while an engine was
        # answering /health on the inference port: the record it overwrote was
        # the only thing naming the model, the pid and the gguf. Adopt what is
        # actually running instead of erasing it. `server_running()` above does
        # not cover this — it reads the same record, so an engine with no record
        # looks like no engine at all.
        from . import orphan as _orphan
        _adopted = _orphan.adopt(port)
        if reattach and not _adopted:
            # R3-CTX-1: asking to reattach to nothing must FAIL, not quietly start
            # a UI with no model. That is the state that produces "no model loaded"
            # and then a harness turn dying with "no model" from the adapter — the
            # failure surfaces two screens away from its cause, and the user has no
            # way to connect them.
            typer.echo(f"--reattach: nothing of Rigma's is serving on "
                       f":{port - 1}, so there is nothing to reattach to")
            typer.echo("        start a model first:  rigma up --model <slug>")
            typer.echo("        or just drop --reattach to get the UI on its own")
            raise typer.Exit(1)
        if _adopted:
            typer.echo(f"adopted the engine already running on :{port - 1} — "
                       f"{_adopted['model_slug']} ({_adopted['quant']}) at "
                       f"{_adopted['ctx']:,} ctx")
            typer.echo("        prompt caching is OFF for this session: the "
                       "launch that would key the cache is gone")
            st.update_state(ui_pid=os.getpid())
        else:
            st.write_state("", "", port, engine_pid=-1, ui_pid=os.getpid(),
                           backend="", use_case=use_case, ctx=0, unloaded=True)
        typer.echo(f"Rigma:  http://127.0.0.1:{port}")
        if not _adopted:
            typer.echo("        pick a model in the UI (Models tab) — it "
                       "downloads, tunes, and loads on demand")
        typer.echo("stop:   Ctrl+C here, or `rigma stop` from any terminal")
        if not no_browser:
            _open_when_listening(port, f"http://127.0.0.1:{port}")
        try:
            _serve_or_exit(port, host)
        finally:
            s_end = st.read_state()
            if s_end:
                st.kill_recorded(s_end, "engine_pid")   # AUDIT F08-1: identity-checked
            st.clear_state()
        return

    # R3-VLLM-4: vLLM takes a different launch path, and it has to be entered
    # BEFORE `resolve()`: that resolves a GGUF against the hardware plan, and a
    # vLLM model is a HuggingFace repo id or a safetensors directory with no GGUF
    # and no llama.cpp fit arithmetic at all. `--model` keeps its meaning — for
    # vLLM it is the model vLLM is asked to serve.
    if _decision.runtime == _engines.VLLM:
        # Speculative decoding on vLLM is its own translation: one JSON object
        # whose `method` names the algorithm, with P-EAGLE and DFlash2 sharing a
        # method with a sibling (spec_decode.VLLM_METHOD). The mode is checked
        # against vLLM's documented method list here rather than at startup,
        # because vLLM profiles the GPU for minutes before it reads it.
        _spec_mode = (spec or "").strip()
        if _spec_mode:
            from . import spec_decode as _sd
            _sup = _sd.support(_spec_mode, _engines.VLLM)
            if _sup.supported is False:
                typer.echo(f"{_sup.reason} — refusing to launch.")
                raise typer.Exit(2)
            if _sup.caveat:
                typer.echo(f"spec: {_sup.caveat}")
            _count_note = _sd.vllm_count_caveat(_spec_mode, spec_n_max or 0)
            if _count_note:
                typer.echo(f"spec: {_count_note}")
            if spec_conf_min or spec_p_min:
                # Both are llama.cpp levers. vLLM does its own rejection
                # sampling and has no flag for either, so saying so beats
                # accepting a threshold that will never be applied.
                typer.echo(
                    "spec: vLLM has no --spec-conf-min/--spec-p-min equivalent "
                    "(it samples its own draft acceptance), so those values are "
                    "not passed to it")
            if _sd.vllm_needs_draft(_spec_mode) and not spec_draft:
                typer.echo(
                    f"vLLM serves {_spec_mode} as method "
                    f"{_sd.VLLM_METHOD[_spec_mode]!r}, which needs a draft "
                    "checkpoint: pass --spec-draft <user/model|directory> "
                    "(MTP and the n-gram methods are the ones that do not)")
                raise typer.Exit(2)
        try:
            _argv = _engines.vllm_argv(
                model, port=port - 1, served_model_name=model,
                max_model_len=ctx, executable="vllm",
                spec_mode=_spec_mode, spec_n_max=spec_n_max or 0,
                spec_draft=(spec_draft or ""))
        except ValueError as e:
            typer.echo(str(e))
            raise typer.Exit(2) from None
        typer.echo(f"starting vllm serve: {model} (first load can take "
                   f"minutes — vLLM profiles memory and captures graphs)...")
        if dry_run:
            typer.echo("would run: " + " ".join(_argv))
            raise typer.Exit(0)
        for needed in (port, port - 1):
            holder = _port_holder(needed)
            if holder:
                typer.echo(f"port {needed} is already in use{holder} — "
                           f"free it or pass a different --port")
                raise typer.Exit(1)
        try:
            sp = _engines.launch_vllm_server(_argv, port - 1)
        except RuntimeError as e:
            typer.echo(str(e))
            raise typer.Exit(1) from None
        # The ENGINE RUNTIME goes in `engine`; `backend` is llama.cpp's compute
        # backend and vLLM does not have one, so it is named rather than guessed.
        # kv_fp stays EMPTY on purpose: it keys llama.cpp's slot cache, and a
        # snapshot must never cross engine runtimes (see the spec).
        st.write_state(model, "", port, engine_pid=sp.proc.pid,
                       ui_pid=os.getpid(), backend="vllm", use_case=use_case,
                       ctx=ctx or 0, gguf="", kv_cache="", kv_fp="",
                       engine=_engines.VLLM)
        typer.echo(f"chat UI:  http://127.0.0.1:{port}")
        typer.echo(f"OpenAI:   http://127.0.0.1:{port}/v1")
        typer.echo("stop:     Ctrl+C here, or `rigma stop` from any terminal")
        if not no_browser:
            _open_when_listening(port, f"http://127.0.0.1:{port}")
        try:
            _serve_or_exit(port, host)
        finally:
            s_end = st.read_state()
            if s_end:
                st.kill_recorded(s_end, "engine_pid")
            try:
                sp.stop()
            except Exception:
                pass
            st.clear_state()
        return

    # AUDIT F15-1: the hardware probe used to run ABOVE the UI-only branch and
    # be discarded, so the README's "no probing" first command spent up to 20s
    # in a PowerShell GPU query (probe.py) before the UI appeared. It is only
    # needed for the resolve path below.
    p = _profile(reg)
    try:
        rp = resolve(p, reg, use_case=use_case, model_override=model)
    except ResolveError as e:
        typer.echo(str(e))
        raise typer.Exit(1) from None
    # The model's stored configuration, under anything asked for on the command
    # line. `rigma up` resolves directly rather than going through
    # perform_switch, so without this a pinned default would apply to the UI's
    # load button and silently not to the CLI.
    _launch = getattr(reg.models.get(rp.model_slug), "launch", None)
    _launch_kv = ""
    _vision = _wants_vision(reg.models.get(rp.model_slug))
    if _launch is not None:
        _d = _launch.as_overrides()
        _launch_kv = _d.get("kv", "")
        if "quant" in _d:
            from .server_ops import _model_on_disk
            want = _d["quant"].strip().lower()
            pick = next((g for g in reg.models[rp.model_slug].ggufs
                         if g.quant.lower() == want), None)
            if pick is not None and _model_on_disk(pick):
                rp.gguf = pick
                rp.origin += "+default-quant"
        if "backend" in _d and _d["backend"] != rp.backend:
            _avail = p.primary_gpu.backends if p.primary_gpu else []
            if _d["backend"] not in _avail:
                typer.echo(f"{rp.model_slug} pins the {_d['backend']} backend, "
                           f"which this GPU does not offer "
                           f"({', '.join(_avail) or 'none'})")
                raise typer.Exit(1)
            rp.backend = _d["backend"]
            rp.origin += "+default-backend"
        _upd = {}
        if ctx is None and "ctx" in _d:
            _upd["ctx"] = _d["ctx"]
        # `kv` is deliberately NOT written straight onto the flags here. It is a
        # CEILING the re-fit below has to price: applying it after the fit let a
        # stored `kv: q8_0` re-impose a cache the fit had rejected, and on this
        # 16GB card ctx 262144 + q8_0 pages 622MB to system RAM with no error.
        # See resolve.fit_for_launch.
        if spec is None and "spec_type" in _d:
            # only when THIS file carries the head — see the --spec branch below.
            # A STORED default that no longer matches the artefact is DROPPED
            # with a word, not fatal: the user did not ask for it this time, and
            # the model may have been re-quantised since. An explicit --spec is
            # the other case, and that one refuses (see the gate below).
            from .hangar import file_has_mtp
            _default_spec_ok = True
            if _d["spec_type"] == "draft-mtp":
                _default_spec_ok = file_has_mtp(rp.gguf) is True
            if _default_spec_ok:
                _upd["spec_type"] = _d["spec_type"]
                _upd["spec_n_max"] = _d.get("spec_n_max") or 1
                # The artefact travels WITH the mode. A stored DFlash2 default
                # whose draft path was dropped would silently become a DFlash
                # v1 launch on whatever file happened to be around.
                if _d.get("spec_draft"):
                    _upd["spec_draft"] = _d["spec_draft"]
                if _d.get("spec_conf_min"):
                    _upd["spec_conf_min"] = _d["spec_conf_min"]
            else:
                typer.echo(f"{rp.model_slug} stores {_d['spec_type']} as a "
                           f"launch default, but {rp.gguf.file} carries no MTP "
                           "tensors — ignoring the stored default")
        if _upd:
            rp.flags = rp.flags.model_copy(update=_upd)
            rp.origin += "+model-default"
    # C10-cli: the three levers C10 made storable per model, as a per-invocation
    # override. They are a REQUEST, not a placement, and they carry the SAME fit
    # obligations as a stored default: the pair must be launchable (`n_ubatch <=
    # n_batch`) and the ubatch must reach the FIT, because llama.cpp sizes its
    # compute buffer from the physical batch. `_cli_spec` below is the spec with
    # the merged launch defaults, so the re-fit at the end of this function
    # prices the ubatch that will actually launch — without it the override
    # would reach the argv but not the arithmetic.
    _cli_spec = None
    if batch is not None or ubatch is not None or ngl is not None:
        from .models import ComboFlags, LaunchDefaults
        _cur = getattr(reg.models[rp.model_slug], "launch", None) \
            or LaunchDefaults()
        _merged = _cur.model_copy(update={
            **({"batch": batch} if batch is not None else {}),
            **({"ubatch": ubatch} if ubatch is not None else {}),
            **({"ngl": ngl} if ngl is not None else {}),
        })
        try:
            # model_copy does not validate; re-run the pair/negative validators.
            _merged = LaunchDefaults.model_validate(_merged.model_dump())
        except ValueError as e:
            _errs = getattr(e, "errors", lambda: [])()
            typer.echo("--batch/--ubatch/--ngl: "
                       + (_errs[0]["msg"] if _errs else str(e)))
            raise typer.Exit(2) from None
        _cli_spec = reg.models[rp.model_slug].model_copy(
            update={"launch": _merged})
        _cli_upd = {}
        if _merged.batch > 0:
            _cli_upd["batch"] = _merged.batch
        if _merged.ubatch > 0:
            _cli_upd["ubatch"] = _merged.ubatch
        if _merged.ngl >= 0:
            _cli_upd["ngl"] = _merged.ngl
        if _cli_upd:
            # The check above validated `_merged` against the MODEL's stored
            # defaults, but `rp.flags` can already carry a `batch` those defaults
            # do not: `resolve._apply_calibration` merges a stored placement's
            # `batch`/`ubatch` into the plan (resolve.py:254-265, and
            # `_CALIBRATION_PLACEMENT_KEYS` names both) on this very `--model`
            # path. `model_copy` does not validate, so a calibration
            # `batch: 1024` plus `--ubatch 2048` passes the check above (the
            # model's batch is unset, so the engine's 2048 stands) and reaches
            # the argv as `-b 1024 -ub 2048`. llama.cpp CLAMPS `n_ubatch` to
            # `n_batch` (src/llama-context.cpp:207, quoted at
            # models.batch_pair_error), so the launch is healthy at 1024 while
            # the plan charged 2048 — a +820.56 MiB over-charge that reports a
            # healthy load as `plan_divergence` (UBATCH-n1, the DR21RN1-n1
            # class). Re-validate the flags that will actually launch, through
            # the same owner (`ComboFlags` -> `batch_pair_error`) every other
            # construction uses.
            _merged_flags = rp.flags.model_copy(update=_cli_upd)
            try:
                _merged_flags = ComboFlags.model_validate(
                    _merged_flags.model_dump())
            except ValueError as e:
                _errs = getattr(e, "errors", lambda: [])()
                typer.echo("--batch/--ubatch/--ngl: "
                           + (_errs[0]["msg"] if _errs else str(e)))
                raise typer.Exit(2) from None
            rp.flags = _merged_flags
            rp.origin += "+cli-request"
    if ctx is not None:
        native = reg.models[rp.model_slug].native_ctx
        rp.flags = rp.flags.model_copy(update={"ctx": max(1024, min(ctx, native))})
        rp.origin += "+ctx-override"
    if reasoning is not None:
        if reasoning not in ("on", "off", "auto"):
            typer.echo("--reasoning must be on, off, or auto")
            raise typer.Exit(2)
        rp.flags = rp.flags.model_copy(update={"reasoning": reasoning})
        rp.origin += "+reasoning-override"
    if reasoning_budget is not None:
        rp.flags = rp.flags.model_copy(
            update={"reasoning_budget": reasoning_budget})
        rp.origin += "+rbudget-override"
    if reasoning_effort is not None:
        # Validated here as well as on the model: a typo would otherwise reach
        # the engine, which stores the string verbatim in the template kwargs and
        # a template that does not know the name simply ignores it — a silent
        # no-op rather than an error.
        from .models import REASONING_EFFORTS
        if reasoning_effort not in REASONING_EFFORTS:
            typer.echo(f"--reasoning-effort must be one of: "
                       f"{', '.join(REASONING_EFFORTS)}")
            raise typer.Exit(2)
        rp.flags = rp.flags.model_copy(
            update={"reasoning_effort": reasoning_effort})
        rp.origin += "+effort-override"
    if ctx_checkpoints is not None:
        if ctx_checkpoints < 0:
            typer.echo("--ctx-checkpoints must be 0 or greater "
                       "(0 disables checkpoints)")
            raise typer.Exit(2)
        rp.flags = rp.flags.model_copy(
            update={"ctx_checkpoints": ctx_checkpoints})
        rp.origin += "+ctxcp-override"
    if fa is not None:
        if fa not in ("on", "off", "auto"):
            typer.echo("--fa must be on, off, or auto")
            raise typer.Exit(2)
        rp.flags = rp.flags.model_copy(update={"flash_attn": fa})
        rp.origin += "+fa-override"
    if spec is not None:
        from . import spec_decode
        if spec not in spec_decode.MODES:
            typer.echo(f"--spec must be one of: {', '.join(spec_decode.MODES)}")
            raise typer.Exit(2)
        rp.flags = rp.flags.model_copy(update={"spec_type": spec})
        rp.origin += "+spec-override"
    if spec_draft is not None:
        try:
            rp.flags = rp.flags.model_copy(update={"spec_draft": spec_draft})
        except ValueError as e:                 # pydantic wraps the message
            typer.echo(str(e))
            raise typer.Exit(2) from None
        rp.origin += "+spec-draft-override"
    if spec_conf_min is not None:
        if not 0 <= spec_conf_min <= 1:
            typer.echo("--spec-conf-min must be a probability in [0, 1]")
            raise typer.Exit(2)
        rp.flags = rp.flags.model_copy(update={"spec_conf_min": spec_conf_min})
        rp.origin += "+spec-conf-override"
    if spec_n_max is not None:
        if spec_n_max < 1:
            typer.echo("--spec-n-max must be at least 1 (llama.cpp's own floor)")
            raise typer.Exit(2)
        rp.flags = rp.flags.model_copy(update={"spec_n_max": spec_n_max})
        rp.origin += "+spec-nmax-override"
    if spec_p_min is not None:
        if not 0 <= spec_p_min <= 1:
            typer.echo("--spec-p-min must be a probability in [0, 1]")
            raise typer.Exit(2)
        rp.flags = rp.flags.model_copy(update={"spec_p_min": spec_p_min})
        rp.origin += "+spec-pmin-override"
    # THE SPECULATIVE GATE. One check for every way a mode can be chosen — the
    # CLI override above, a stored per-model default below, or a registry combo —
    # because the failure it prevents is not a typo: a draft head the file does
    # not carry resets the Vulkan driver, and a --spec-type the engine build does
    # not know is an argparse exit after the download. `_spec_verdict` returns
    # (refusal, warning); only the first is fatal.
    _eng_exe = ""
    # Computed here rather than 40 lines below because the gate needs it, and
    # because "which OS's engine directory" is a fact about the machine, not
    # about the plan.
    os_name = {"Windows": "windows", "Linux": "linux",
               "Darwin": "darwin"}[platform.system()]
    if rp.flags.spec_type and rp.flags.spec_type != "none":
        # (REVIEW-2026-11 specdecode-2, -7) Only an engine already on disk, and
        # only when the model is too: this runs before --dry-run exits and before
        # the download prompt, so it must not fetch, and an absent model has not
        # chosen its engine yet. The launch loop asks again with the real one.
        from .server_ops import installed_engine_for_plan
        _eng_exe = installed_engine_for_plan(rp, os_name)
    _refuse, _warn = _spec_verdict(rp, engine_exe=_eng_exe)
    if _refuse:
        typer.echo(f"{_refuse} — refusing to launch.")
        raise typer.Exit(2)
    if _warn:
        typer.echo(f"spec: {_warn}")
    # Re-fit against what will ACTUALLY be resident: no projector when vision is
    # off, plus the draft cache when speculation is on. Otherwise the plan
    # reserves 600MB for a projector it will not load and nothing for a draft
    # cache it will, and lands on a needless offload.
    # AUDIT F18: docs/audit-2026-09-04-full.md — this sits BELOW the overrides
    # now. --ctx and --spec both move the answer, and running it above them
    # meant `rigma up --spec ...` budgeted a draft cache of the wrong size, or
    # none at all.
    _spec_r = _cli_spec or reg.models.get(rp.model_slug)
    if _spec_r is not None:
        from .server_ops import launch_fit_spec as _fit_spec
        _spec2, _differs = _fit_spec(_spec_r, rp.flags, vision=_vision)
        # A CLI --batch/--ubatch/--ngl is a reason to re-fit even when nothing
        # else moved: the ubatch must be charged and the ngl clamped against
        # the fit at THAT physical batch.
        if _launch is not None or _differs or _cli_spec is not None:
            from .resolve import fit_for_launch as _fit_launch
            from .resolve import step_down_notice as _step_notice
            from .resolve import draft_bytes_for as _draft_bytes
            _fl, _stepped = _fit_launch(
                _spec_r, rp.gguf, p, rp.flags.ctx, kv=_launch_kv,
                vision=_vision, spec_type=rp.flags.spec_type,
                n_max=rp.flags.spec_n_max, backend=rp.backend,
                explain=rp.explain, draft_bytes=_draft_bytes(rp.flags))
            if _fl is not None:
                rp.flags = rp.flags.model_copy(update={
                    "ngl": _fl.ngl, "n_cpu_moe": _fl.n_cpu_moe,
                    "cache_type_k": _fl.cache_type_k,
                    "cache_type_v": _fl.cache_type_v})
            if _stepped:
                typer.echo(_step_notice(_stepped, rp.backend,
                                        rp.flags.cache_type_k, rp.flags.ctx))
    typer.echo(f"plan: {rp.model_slug} {rp.gguf.quant} on {rp.backend} "
               f"({rp.origin})")
    # C10-nits N3: `explain` is where the resolver records what it actually did
    # when a request could not be honoured — "launch default ngl 999 exceeds
    # what fits at ctx ...: using 57", a calibration override, a cache
    # step-down. The launch path never showed any of it, so `rigma up` could run
    # at a clamped ngl with no notice while `rigma plan --explain` showed the
    # note. Surface the same lines at launch.
    for _why in rp.explain:
        typer.echo(f"  {_why}")
    # AUDIT F15-3: this prints the SAME argv the launch below passes to
    # launch_server, including --mmproj/--chat-template-file/--slot-save-path.
    typer.echo("argv: " + " ".join(_launch_argv(rp, reg, port - 1)))
    if dry_run:
        raise typer.Exit(0)
    for needed in (port, port - 1):
        holder = _port_holder(needed)
        if holder:
            typer.echo(f"port {needed} is already in use{holder} — "
                       f"free it or pass a different --port")
            raise typer.Exit(1)
    # AUDIT F08-5: below the port check, so the parent only claims success once
    # the port it is about to use has been validated.
    if detach:
        _spawn_detached(port)
        raise typer.Exit(0)
    if not yes:
        typer.confirm(
            f"download engine + model ({rp.gguf.bytes / 2**30:.1f} GB)?", abort=True)
    from .resolve import fallback_plans
    candidates = [rp, *fallback_plans(rp, reg, p)]
    # A8b: the fingerprint is computed HERE, once, for the candidate that
    # actually launches, and the SAME value is what `write_state` records below
    # and what the restore is asked for. Re-deriving it after the launch would
    # let the offered slot and the recorded key disagree.
    from . import kvcache as _kvcache
    kv_fp = ""
    sp = None
    for i, cand in enumerate(candidates):
        try:
            # R3-ENG-3: the same seam `perform_switch` uses. Calling `ensure_engine`
            # directly here meant a registered engine was bypassed on the CLI path, so
            # `rigma up --model <pq2_0 model>` launched the pin, the pin refused type 142,
            # and the fallback ladder below quietly served SmolLM2 instead.
            # C3: `engine_binary_for_plan` also FREEZES the chosen binary's fork identity
            # onto `cand`, BEFORE `ensure_model` on the next line can put the model on
            # disk. Re-deriving it later — at argv-build time — named the fork for a model
            # that was absent when the pinned binary was chosen, so the pin was launched
            # with the fork-only `--reasoning-effort` and died in argparse.
            from .server_ops import engine_binary_for_plan as _engine_binary_for_plan
            exe, _eb = _engine_binary_for_plan(cand, os_name)
            model_path = runtime.ensure_model(cand.gguf)
            # (REVIEW-2026-11 specdecode-1) The gate above could not read a gguf
            # that was not on disk yet; now it is, so the head check it deferred
            # happens here, before calibration or the launch can ask for it.
            if cand.flags.spec_type and str(exe) != _eng_exe:
                # (specdecode-7) The binary the gate did not ask: asked now, with
                # the one this loop actually chose.
                _refuse, _warn = _spec_verdict(cand, engine_exe=str(exe))
                if _refuse:
                    typer.echo(f"{_refuse} — refusing to launch.")
                    raise typer.Exit(2)
                if _warn:
                    typer.echo(f"spec: {_warn}")
            from . import spec_decode as _sd_head
            from .hangar import file_has_mtp as _has_mtp
            if (cand.flags.spec_type in _sd_head.TARGET_HEAD
                    and _has_mtp(cand.gguf) is not True):
                typer.echo(f"{cand.gguf.file} carries no readable MTP tensors "
                           f"— {cand.flags.spec_type} would reset the GPU "
                           "driver rather than fail cleanly. Refusing.")
                raise typer.Exit(2)
            extra = []
            spec_c = reg.models.get(cand.model_slug)
            # AUDIT F18: docs/audit-2026-09-04-full.md — the plan frees the
            # projector's memory and hands it to more GPU layers, so attaching
            # it here anyway overcommits the card (and `ensure_model` DOWNLOADS
            # it first). Asked per candidate: a fallback is a different model
            # with its own opinion. AUDIT F15-3: the flag list itself is built by
            # the shared `_launch_extra`, the same helper the preview uses.
            mm_path = None
            if (spec_c is not None and spec_c.mmproj is not None
                    and _wants_vision(spec_c)):
                mm_path = runtime.ensure_model(spec_c.mmproj)
            extra = _launch_extra(cand, reg, mm_path)
            from .bench import auto_calibrate, is_calibrated
            if (ctx is None and not no_calibrate and cand.backend != "cpu"
                    and os.environ.get("RIGMA_AUTO_CALIBRATE", "1") != "0"
                    and not is_calibrated(cand.model_slug, cand.gguf.quant,
                                          cand.backend, cand.flags)):
                typer.echo(f"tuning {cand.model_slug} for your hardware "
                           f"(one-time, a few minutes)...")
                cand = auto_calibrate(
                    cand, exe, model_path, port=port - 1, extra_args=extra or None,
                    progress=lambda lbl: typer.echo(f"  trying {lbl} ..."))
            typer.echo(f"starting llama-server: {cand.model_slug} "
                       f"{cand.gguf.quant} (first load can take minutes)...")
            # R3-MEM-1: the pre-flight check, HERE because this is the first point
            # where both the engine binary and the model file exist — the oracle
            # needs the real GGUF and cannot run before `ensure_model` fetched it.
            # Deliberately placed BEFORE launch_server and deliberately never
            # blocking: it reports, and only a plan that provably does not fit is
            # worth refusing, which the caller opts into with --verify.
            if verify:
                _verify_plan_or_explain(cand, refuse=refuse)
            sp = runtime.launch_server(exe, cand, model_path, port=port - 1,
                                       extra_args=extra or None)
            rp = cand
            # A8b (BACKLOG follow-up to A8): the server path offers the saved
            # slot to the engine it just started; the CLI path recorded the
            # fingerprint and never did, so every `rigma up` paid the full
            # prefill even when the exact cache sat on disk. Mirror it here.
            # `restore` does NOT raise on the ordinary refusal — it returns
            # `(False, reason)` — so the reason has to be read from the tuple,
            # exactly as A8 fixed in server_ops.perform_switch. `kv_fp` is
            # still recorded below on failure, deliberately: it keys the unload
            # save that overwrites the blob the engine could not read (see the
            # A8 note in server_ops.py).
            kv_fp = _kvcache.launch_fingerprint(rp, exe)
            kv_err: str | None = None
            try:
                _restored, kv_err = _kvcache.restore(
                    port - 1, runtime.rigma_home() / "sessions", kv_fp)
            except Exception as e:      # restore() reports, it does not raise
                kv_err = str(e)[:200]
            if kv_err:
                # A8b-n1: the server path logs the refusal at WARNING
                # (server_ops.perform_switch); this path echoed it and left no
                # trace, so a refusal on the launch path a CLI user actually
                # runs was the one with nothing to diagnose afterwards. Same
                # message and level as the server, so a grep for
                # "kv-cache restore failed" finds either.
                _log.warning("kv-cache restore failed for %s [%s]: %s — "
                             "re-prefilling from zero", rp.model_slug, kv_fp,
                             kv_err)
                # The note is the user-facing half, echoed exactly once. A8b-n2:
                # the old `rp.explain.append(cold)` was inert here — the explain
                # loop at the top of `up` had already run, nothing after this
                # reads `rp.explain`, and `write_state` does not persist it — so
                # it was removed rather than left looking like a report.
                typer.echo(_kvcache.restore_failure_note(kv_err))
            break
        except typer.Exit:
            # A refusal above (specdecode-1) is a decision, not a failed launch
            # to fall back from; `typer.Exit` is a `RuntimeError` (see the
            # `_VerifyRefused` note), so it has to be let through first.
            raise
        except _VerifyRefused:
            # A5c: `--verify --refuse` said no. `typer.Exit` is a RuntimeError,
            # so without this clause the ladder below would read the refusal as
            # a failed launch and quietly serve the NEXT model — the opposite of
            # what was asked. A refusal is a decision, not a fallback.
            raise
        except RuntimeError as e:
            typer.echo(str(e).splitlines()[0])
            if i + 1 < len(candidates):
                nxt = candidates[i + 1]
                typer.echo(f"falling back -> {nxt.model_slug} {nxt.gguf.quant} "
                           f"({nxt.origin})")
    if sp is None:
        # AUDIT F15-7: `~` is POSIX shorthand — Explorer and cmd do not expand
        # it, so the one message that says where the failure was logged named a
        # path the user could not open. Print the directory actually written.
        typer.echo(f"all fallbacks failed — see logs in "
                   f"{runtime.rigma_home() / 'logs'}")
        raise typer.Exit(1)
    # Both caches are keyed by `kv_fp`, and an EMPTY one disables them silently
    # rather than loudly: `serve._prefix_ctx` returns None on a falsy fp, so
    # `_prefix_warm`/`_prefix_snapshot` become no-ops, and `perform_unload` skips
    # its KV save for the same reason. `rigma up` launches through here, so
    # omitting this turned off prefix reuse AND restore-on-unload for every
    # CLI-started run — the whole reason a long conversation re-prefilled from
    # zero. `write_state` reverts unnamed fields to their defaults by design, so
    # the launch path has to name it. A8b: this is the SAME `kv_fp` the restore
    # above was asked for, computed once in the launch loop.
    # DR2-1-res: record the placement this launch applied (`rp` is the launched
    # candidate, set just above), so the VRAM axis can rebuild a device-side
    # prediction instead of assuming "fully resident".
    from .server_ops import plan_placement as _plan_placement
    st.write_state(rp.model_slug, rp.gguf.quant, port,
                   engine_pid=sp.proc.pid, ui_pid=os.getpid(),
                   backend=rp.backend, use_case=use_case, ctx=rp.flags.ctx,
                   gguf=rp.gguf.file,
                   kv_cache=rp.flags.cache_type_k or "",
                   kv_fp=kv_fp,
                   engine=_engines.LLAMACPP,
                   # a projector this launch left off must stay off: perform_switch
                   # reads no_vision back when the caller has no opinion, and a
                   # ctx change from the UI would otherwise reload it
                   no_vision=not _wants_vision(reg.models.get(rp.model_slug)),
                   placement=_plan_placement(rp))
    typer.echo(f"chat UI:  http://127.0.0.1:{port}")
    typer.echo(f"OpenAI:   http://127.0.0.1:{port}/v1")
    typer.echo("stop:     Ctrl+C here, or `rigma stop` from any terminal")
    if not no_browser:
        _open_when_listening(port, f"http://127.0.0.1:{port}")
    try:
        _serve_or_exit(port, host)
    finally:
        s_end = st.read_state()
        if s_end:
            # AUDIT F08-1: identity-checked — the engine may have been switched
            st.kill_recorded(s_end, "engine_pid")
        try:
            sp.stop()
        except Exception:
            pass
        st.clear_state()
