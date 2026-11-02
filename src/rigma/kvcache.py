"""Keep the prompt cache across an engine restart.

llama-server already caches prompts well *while it is running*: prefix reuse per
slot, `--cache-reuse` for edits that are not a clean prefix, and idle slots
spilled to host RAM. All of it dies with the process. Unload the engine to free
the card, load it again, and a long conversation re-prefills from zero —
measured on this machine, a 120K window at ~560 t/s is **four minutes** before
the first token.

llama-server can write a slot's KV cache to disk (`--slot-save-path`, which
rigma already passes) and read it back. Nothing called it. This does.

THE DANGEROUS PART, and why the naming works the way it does: a saved KV cache
is only meaningful under the exact configuration that produced it. Restore one
taken at a different context length, cache type, quant, layer split or engine
build and the model does not error — it generates fluent, subtly wrong text
from a cache that does not describe its own history. There is no checksum in
the format that would catch it.

So the file is NAMED for its configuration. `fingerprint()` hashes everything a
cache depends on, and restore only ever asks for the file whose name matches the
configuration being launched right now. A mismatch cannot be restored because
the name it would need does not exist. That is a stronger guarantee than
comparing fields after loading, and it is why the fingerprint is a pure function
with its own tests.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import httpx

from .atomicio import atomic_write_json

# Slot 0 is the user's conversation; slot 1 is Rigma's own aux calls
# (auto-title, compaction, delegate). Only the conversation is worth persisting.
MAIN_SLOT = 0
AUX_SLOT = 1

# Which chat slot 0 holds, for the engine process named by `generation`. A
# permanent delete (owner request 2026-11-02) must erase the deleted chat from
# the live engine, but erasing slot 0 when ANOTHER chat sits there costs the
# owner a multi-minute re-prefill for nothing — so the delete needs to know.
# A file beside the dumps, not process memory: `rigma unload` names the owner
# in the dump's meta from another process, and so can a CLI delete.
RESIDENT_FILE = "slot0.json"

# Every field a saved cache depends on. Named explicitly rather than "whatever
# is in the dict" so that adding a flag to ComboFlags cannot silently widen what
# counts as the same cache.
FINGERPRINT_FIELDS = (
    "model", "quant", "gguf", "backend", "engine", "engine_version",
    "ctx", "cache_type_k", "cache_type_v",
    "ngl", "n_cpu_moe", "spec_type", "spec_n_max",
    # The DRAFT ARTEFACT is part of the cache's identity: two launches whose
    # only difference is which draft gguf they loaded (DFlash v1 vs DFlash2,
    # mainline vs PrismML DSpark) still write different drafts, and a snapshot
    # is a claim about the run that produced it. `spec_conf_min` is here for the
    # same reason: DSpark truncates a block by its own confidence threshold, so
    # it changes what the cache was built against even though the KV layout is
    # identical. Both default to "" and 0.0, which is what every record written
    # before this existed already means.
    "spec_draft", "spec_conf_min", "spec_p_min",
    # AUDIT 02-3: the calibration sweep always trials `flash_attn: off`
    # (bench.quick_configs/sweep_configs) and the winner is applied on a later
    # launch, so two engines that differ only in `-fa` used to name the SAME
    # kv-<fp>.bin. llama.cpp selects the KV layout with flash attention
    # (quantised V is stored transposed on the FA path), so a restore across
    # that flip is exactly the "cache that does not describe its own history"
    # this naming scheme exists to make impossible. Including the flag is the
    # conservative direction even though the save/load format could not be
    # exercised here: an unnecessary extra cache costs disk, a missing one
    # costs correctness.
    "flash_attn",
)

# VLLM-1 (docs/review/findings-r3/17-vllm-engine.md): `engine` is the binary
# PATH, and a path is not a build. Replacing the binary in place — which is
# exactly how a hand-installed fork arrives — left the name unchanged, so a
# cache taken under the old build was restorable under the new one. The finding
# framed this as the runtime axis (llama.cpp vs vLLM); the same defect exists
# WITHIN llama.cpp whenever two builds share a path. `engine_version` is the
# MEASURED identity of the build at that path, read from `engine_identity`, the
# one source the rest of the code uses for "which build is this", so a build
# change invalidates the cache exactly when calibration would go stale.
#
# Adding a field changes every hash and therefore invalidates every cache
# already on disk. That is the intended, safe direction: `fingerprint` maps a
# MISSING field to the NUL sentinel, so an entry written by the old field list
# reads as "unknown" and is never accepted — it does not crash and it does not
# match. The user pays one re-prefill; the alternative is a context that does
# not describe its own history.

# How many saved caches to keep. Each is roughly ctx x the KV bytes per token —
# ~2.9GB for a 120K window at q5_1 — so this is disk measured in tens of GB.
KEEP_CACHES = 3


def fingerprint(cfg: dict) -> str:
    """A stable short hash of everything a KV cache is only valid under.

    Pure. Key order does not matter, absent fields are distinct from empty ones,
    and any change to any field in FINGERPRINT_FIELDS produces a different
    hash — which is the whole safety property, since the hash is what decides
    whether a cache on disk may be restored.
    """
    # The sentinel is hoisted rather than inlined: a backslash inside an f-string
    # expression is 3.12-only syntax, and this package supports 3.11. The string
    # this builds must stay byte-identical — the hash is what decides whether a
    # cache on disk may be restored, so changing it invalidates every saved cache.
    parts = []
    nul = "\x00"
    for k in FINGERPRINT_FIELDS:
        v = cfg.get(k)
        parts.append(f"{k}={nul if v is None else v}")
    blob = "\x1f".join(parts).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def cache_name(fp: str) -> str:
    """Filename llama-server will use, relative to --slot-save-path."""
    return f"kv-{fp}.bin"


def _meta_path(save_dir: Path, fp: str) -> Path:
    return save_dir / f"kv-{fp}.json"


def generation(state: dict) -> str:
    """The engine PROCESS a statement about its slots is true of: pid plus its
    create time, so a restart under the same pid is a different engine."""
    return f"{state.get('engine_pid')}:{state.get('engine_started_at')}"


def note_resident(save_dir: Path, gen: str, chat: str | None) -> None:
    """Record what slot 0 of engine `gen` holds: a chat id, "" for nothing,
    or None for "unknown" — a request whose slot llama-server chose.

    Written only when it changes, so the per-turn call is a read in the
    common case. Never raises: a missing record reads as unknown, and unknown
    only ever costs an erase, never a missed one.
    """
    rec = {"gen": gen, "chat": chat}
    path = save_dir / RESIDENT_FILE
    try:
        if json.loads(path.read_text(encoding="utf-8")) == rec:
            return
    except (OSError, ValueError):
        pass
    try:
        save_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, rec)
    except Exception:
        pass


def resident(save_dir: Path, gen: str) -> str | None:
    """The chat slot 0 of engine `gen` holds ("" = nothing), or None when that
    is not known — no record, or a record about another engine process."""
    try:
        rec = json.loads((save_dir / RESIDENT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(rec, dict) or rec.get("gen") != gen:
        return None
    chat = rec.get("chat")
    return chat if isinstance(chat, str) else None


def slot_action(port: int, slot: int, action: str, filename: str,
                timeout: float = 120.0) -> str | None:
    """One call to llama-server's slot save/restore. Returns None on success.

    Shared with prefixcache so there is a single place that knows the shape of
    this endpoint — it is enabled by --slot-save-path and takes the filename
    relative to that directory.
    """
    try:
        r = httpx.post(f"http://127.0.0.1:{port}/slots/{slot}",
                       params={"action": action},
                       json={"filename": filename}, timeout=timeout)
        if r.status_code != 200:
            return f"engine refused the {action} ({r.status_code})"
    except Exception as e:
        return str(e)[:200]
    return None


def engine_identity(backend: str = "") -> str:
    """The measured identity of the engine build a launch on `backend` will use.

    VLLM-1. Deliberately delegates to `server_ops.engine_version`, which is the
    single answer the rest of the code already uses to "which build is this"
    (`resolve._engine_now`, `bench._engine_version`): it runs the binary's own
    `--version` and returns `engine_build`'s build+commit identity, falling back
    to the manifest version when no binary can be run. Going through the same
    source means a KV cache is invalidated exactly when calibration would go
    stale, rather than on a second, subtly different notion of "changed".

    Never raises: an unreadable engine is "unknown" (`""`). `fingerprint` hashes
    an absent field differently from an empty one, so "unknown" can never
    compare equal to a real build identity.

    WHAT THIS CANNOT DETECT: a vLLM runtime. There is no vLLM version probe
    anywhere in the codebase, and vLLM is not wired into this launch path, so
    `server_ops.engine_version` has no answer for it. The `engine` field (the
    executable path) is what separates two runtimes today; whenever vLLM is
    wired in it must be given its own identity here rather than inheriting
    llama.cpp's manifest string.
    """
    try:
        from .server_ops import engine_version
        return engine_version(backend)
    except Exception:
        return ""


def config_of(plan, engine: str = "", engine_version: str | None = None) -> dict:
    """The fingerprint input for a RunPlan. One place, so the launch path and
    the restore path cannot drift into disagreeing about what "the same
    configuration" means.

    `engine` is the binary PATH; `engine_version` is the measured identity of
    the build at that path (VLLM-1). When the caller does not supply one it is
    read from `engine_identity(plan.backend)`, the same source the rest of the
    code uses, so both launch paths get it without repeating the expression.
    """
    f = plan.flags
    if engine_version is None:
        engine_version = engine_identity(getattr(plan, "backend", ""))
    return {
        "model": plan.model_slug, "quant": plan.gguf.quant,
        "gguf": plan.gguf.file, "backend": plan.backend, "engine": engine,
        "engine_version": engine_version,
        "ctx": f.ctx, "cache_type_k": f.cache_type_k,
        "cache_type_v": f.cache_type_v, "ngl": f.ngl,
        "n_cpu_moe": f.n_cpu_moe, "spec_type": f.spec_type,
        "spec_n_max": f.spec_n_max, "spec_draft": f.spec_draft,
        "spec_conf_min": f.spec_conf_min, "spec_p_min": f.spec_p_min,
        "flash_attn": f.flash_attn,
    }


def launched_engine_identity(rp, exe) -> str:
    """The measured identity of the binary that WILL run (A13b).

    `config_of`'s default — `engine_identity(plan.backend)` — answers for the
    PIN's directory: it looks under `~/.rigma/engines/<manifest version>/<backend>`.
    `engine_binary_for` does not always choose that binary. When a model's tensor
    types need a REGISTERED engine it launches one from an arbitrary path (this
    machine has `prism-b10743-vulkan` and `prism-b10743-hip`), and the fingerprint
    recorded that path beside the PIN's version — so an in-place swap of the
    registered engine produced the same fingerprint and a cache taken under the
    old build was restored under the new one. The path is not the build.

    `launch_fingerprint` already receives the exe that will actually run, so the
    identity is measured from THAT file. When the file cannot be measured the
    identity is still the file's — see `_unmeasured_engine_identity` (DR7); it is
    never a guess and never silently the pin's.
    """
    from . import engine_build
    try:
        got = engine_build.cached_build(exe)
        if got.ok:
            return got.identity
    except Exception:
        pass
    return _unmeasured_engine_identity(rp, exe)


def _unmeasured_engine_identity(rp, exe) -> str:
    """The identity of a binary whose own `--version` could not be read (DR7).

    A13b made the identity the binary that will run, but only while that binary
    could be measured. `--version` can time out or fail on a perfectly good file
    (a slow cold read, an antivirus scan, a missing runtime), and the fallback
    was `engine_identity(backend)` — the PIN directory's identity. A REGISTERED
    engine swapped in place for another unmeasurable build then hashed to the
    same `(path, pin identity)`, so the old build's KV cache was restored under
    the new one. That is A13b one measurement failure later.

    `engine_build._file_key` is the (path, size, nanosecond mtime) key the build
    memo is already built on (A13d), so folding its size and mtime in is the
    same notion of "this file" the rest of the code trusts. The path is left
    out on purpose: the fingerprint's `engine` field already carries it, and the
    path cannot distinguish two builds at one path — which is the whole defect.

    A pinned launch is untouched while its `--version` answers (that path
    returns `got.identity` above, byte-identical to the pre-A13b expression).
    When the pin ITSELF cannot be measured the value changes from the manifest
    string to manifest+file:<size>:<mtime_ns> — but that is not an orphaning
    storm: a normal pin launch recorded the MEASURED identity, so a cache keyed
    on the manifest string could never have matched it anyway. The file key is
    stable for an unchanged file, so caches still match across restarts; only a
    replacement of the file invalidates, which is the point.
    """
    from . import engine_build
    base = engine_identity(getattr(rp, "backend", ""))
    _path, size, mtime_ns = engine_build._file_key(Path(exe))
    return f"{base}+file:{size}:{mtime_ns}"


def launch_fingerprint(rp, exe) -> str:
    """The fingerprint for a plan that is about to be launched.

    ONE definition on purpose. There are two ways to start an engine — `rigma up`
    and the UI's switch/reload — and each must record the fingerprint of what it
    actually launched, because everything downstream trusts the recorded value
    rather than re-deriving it. Two copies of this expression is exactly how they
    stop agreeing, and a disagreement here is the silent-corruption case this
    module exists to prevent.

    The engine identity comes from the launched binary, not from the backend's
    pin directory — see `launched_engine_identity`. For a pinned launch the two
    are the same file, so the fingerprint is unchanged.
    """
    return fingerprint(config_of(rp, str(exe),
                                 engine_version=launched_engine_identity(rp, exe)))


def save(port: int, save_dir: Path, fp: str, *, meta: dict | None = None,
         slot: int = MAIN_SLOT,
         timeout: float = 120.0) -> tuple[str | None, str | None]:
    """Write the slot's KV cache to disk under `fp`. Returns (fp, error).

    The fingerprint is passed in rather than derived: at unload time the plan
    that produced the running engine is no longer to hand, and re-deriving it
    could silently disagree with what was actually launched — which is exactly
    the mismatch this module exists to prevent."""
    err = slot_action(port, slot, "save", cache_name(fp), timeout)
    if err:
        return None, err
    try:
        _meta_path(save_dir, fp).write_text(
            json.dumps({**{k: (meta or {}).get(k) for k in FINGERPRINT_FIELDS},
                        # whose conversation this is, so a permanent delete
                        # can find it (owner request 2026-11-02); None when
                        # slot 0's occupant was not known at unload
                        "chat": (meta or {}).get("chat"),
                        "saved_at": time.time()}, indent=2), encoding="utf-8")
    except OSError:
        pass          # the cache itself is what matters; metadata is for humans
    return fp, None


def restore(port: int, save_dir: Path, fp: str, *, slot: int = MAIN_SLOT,
            timeout: float = 120.0) -> tuple[bool, str | None]:
    """Load the KV cache saved under EXACTLY this fingerprint.

    Returns (restored, note). Not finding one is the normal case after any
    config change and is not an error.
    """
    blob = save_dir / cache_name(fp)
    if not blob.is_file():
        return False, None
    err = slot_action(port, slot, "restore", cache_name(fp), timeout)
    return (False, err) if err else (True, None)


def restore_failure_note(kv_err: str) -> str:
    """The user-facing line for a slot the engine would not load (A8/A8b).

    ONE definition on purpose, for the same reason `launch_fingerprint` is: both
    launch paths offer the saved slot — `rigma up` in cli.py and the UI's switch
    in server_ops.py — and a refusal must read identically on both, or the two
    drift into two different accounts of the same event. The "about four
    minutes" figure is the measurement in this module's docstring (120K window,
    ~560 t/s prefill on this machine), not a new claim.
    """
    return (f"the saved prompt cache for this exact configuration would not "
            f"load ({kv_err}) — this conversation will be re-prefilled from "
            f"zero, about four minutes on a 120K window. The cache is "
            f"rewritten when the model is next unloaded.")


def prune(save_dir: Path, keep: int = KEEP_CACHES) -> list[str]:
    """Drop all but the `keep` newest caches. Returns what was removed.

    These files are gigabytes each. Without this the directory grows by one
    full context every time the engine is restarted under a new configuration,
    and nothing else ever deletes them.
    """
    try:
        blobs = sorted((p for p in save_dir.glob("kv-*.bin") if p.is_file()),
                       key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return []
    removed = []
    for p in blobs[max(0, keep):]:
        try:
            p.unlink()
            removed.append(p.name)
            meta = p.with_suffix(".json")
            if meta.is_file():
                meta.unlink()
        except OSError:
            continue
    return removed


def saved_fps(save_dir: Path) -> set[str]:
    """The fingerprints a dump exists for — each a config a prefix snapshot of
    some chat may also have been keyed under."""
    try:
        return {p.stem[3:] for p in save_dir.glob("kv-*.bin")}
    except OSError:
        return set()


def purge(save_dir: Path, chat: str) -> tuple[int, int, list[str]]:
    """Delete the dumps that may hold `chat`; (dumps removed, bytes freed,
    files that could not be deleted).

    Owner request 2026-11-02, permanent delete. A dump whose meta names this
    chat goes, and so does one that names NO chat — written before owners were
    recorded, or at an unload when slot 0's occupant was unknown — because an
    unknown owner could be this chat. A dump naming another chat stays.
    """
    try:
        blobs = list(save_dir.glob("kv-*.bin"))
    except OSError:
        return 0, 0, []
    count = freed = 0
    failed: list[str] = []
    for blob in blobs:
        meta_path = blob.with_suffix(".json")
        try:
            owner = json.loads(meta_path.read_text(encoding="utf-8")).get("chat")
        except (OSError, ValueError, AttributeError):
            owner = None
        if owner and owner != chat:
            continue
        for p in (blob, meta_path):
            try:
                size = p.stat().st_size
                p.unlink()
            except FileNotFoundError:
                continue
            except OSError:
                failed.append(str(p))
                continue
            freed += size
            count += p is blob
    return count, freed, failed


def dump_owner(save_dir: Path, fp: str) -> str | None:
    """The chat the dump for `fp` was taken from, or None when unknown."""
    try:
        meta = json.loads(_meta_path(save_dir, fp).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    chat = meta.get("chat") if isinstance(meta, dict) else None
    return chat if isinstance(chat, str) and chat else None


def note_restored(save_dir: Path, fp: str, state: dict) -> None:
    """After a launch restored the dump for `fp`, slot 0 of the NEW engine
    holds that dump's chat. Recording it means a delete of some other chat does
    not erase the slot the restore just spent seconds filling (review
    2026-11); a dump with no owner recorded leaves the occupant unknown."""
    note_resident(save_dir, generation(state), dump_owner(save_dir, fp))
