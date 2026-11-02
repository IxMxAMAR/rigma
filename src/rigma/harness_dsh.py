"""Hand one chat turn to the DeepSeek Harness, across a process boundary.

WHY A SUBPROCESS AND NOT AN IMPORT.

DSH owns its own agent loop, its own tools and its own system prompt. It is a
Node runtime reached through a pure-Python SDK that is NOT installed in Rigma's
venv. Importing it here would put a second agent loop — and a Node child it can
wedge on — inside the process that is streaming a chat. So Rigma only ever
spawns `python -m rigma._dsh_runner` with the checkout's SDK source prepended to
that child's PYTHONPATH, and speaks NDJSON to it. Rigma's venv stays untouched,
and a hung DSH is a hung child — killable — rather than a hung server.

WHAT THE PARENT SEES is a batch turn with live progress: `notice` events arrive
while DSH works, then one final `text`. The SDK has no streaming text callback
and no cancel API — `on_notification` is the only live hook, and closing the
child is the only interrupt. Nothing here pretends otherwise.

NOTHING HERE KNOWS ABOUT SSE, either. The transport is one JSON object per line
on the child's stdout, so a malformed line is a skipped line and never a crash.
"""
from __future__ import annotations

import atexit
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

# THE BUILD THIS ADAPTER WAS MEASURED AGAINST. Not empty, and the distinction is
# load-bearing: `conformance` computes drift as
# `(have != want) if (have and want) else None`, so an empty value here would turn DSH
# drift detection off and report "unknown" forever.
#
# This comment used to say the value was "Deliberately EMPTY ... DSH has never been
# driven end to end from this machine", which was the opposite of the line under it and
# cited a module docstring that says no such thing. The measurements are real and dated
# (see :93, :115 and :781 below, and the `hardware`-marked live test in
# `tests/test_harness_dsh_live.py`, which runs a real turn when asked for by name).
#
# Empty still means "unknown" for an adapter that has not been measured. This one has.
#
# THE VALUE NOW COMES FROM `data/compat.yaml`, so Rigma <-> DSH <-> mcode are
# pinned in one place instead of three. It read "0.1.6-alpha.2" for a checkout
# that had moved to 0.2.0-rc.2, and the cost was not a wrong warning: 0.2.0-rc.2
# made `protocol` FATAL at mount, so the generated patch killed every turn
# before it reached the model. A stale pin in one file per adapter is how that
# stayed invisible. `tests/test_harness_compat.py` fails if this and the matrix
# ever disagree again.
#
# IT IS DEFINED BEFORE THE `.harness` IMPORTS BELOW, and that placement is not
# cosmetic — it is the same hazard `harness_mcode.py` documents at its own
# `VERIFIED`, which this module had and did not avoid. `harness.py` builds its
# BACKENDS table at import time and reads this value through `_verified_of`,
# which does `importlib.import_module(".harness_dsh")`. When something imports
# THIS module first, that re-import finds a HALF-INITIALISED module already in
# `sys.modules` and caches "" as "nobody verified this" — so DSH drift detection
# switched itself off depending on import order. Measured, three orders:
#
#   import rigma.harness                -> conformance("dsh")["verified"] == "0.2.0-rc.2"
#   import rigma.harness_dsh, rigma.harness -> conformance("dsh")["verified"] == ""      (broken)
#   import rigma.harness_mcode, rigma.harness -> "0.2.0-rc.2"                            (immune)
#
# `data.compat` imports only `importlib.resources` and `pathlib`, so pulling it
# up here stays clear of the cycle.
from .data import compat as _compat

VERIFIED = _compat.version("dsh")

# The seam's event vocabulary, shared with every other adapter. Re-exported
# rather than redefined so a driver and the turn loop cannot drift apart — and
# so `harness_dsh.TurnEvent` keeps naming the same type.
from .harness import TurnEvent          # noqa: E402
from . import harness as _harness       # noqa: E402

# The checkout this machine actually has. The env override exists because a
# checkout is a user's directory, not a fact about Rigma.
_DEFAULT_HOME = r"C:\AI\deepseek-harness"
_PATCH_NAME = "rigma-dsh-patch.yaml"
# A SECOND patch, for the skill provider's roots. Kept separate from the one above
# because that one is regenerated per TURN (it carries the window and token
# budget) while this one is per RUNTIME (it carries a path that does not change).
_SKILLS_PATCH_NAME = "rigma-dsh-skills.yaml"
# A THIRD patch, for Rigma's own MCP server. Per RUNTIME like the skills one,
# because it carries `sys.executable` and the chat's workspace — neither of which
# the shipped capability patch can hold.
_MCP_PATCH_NAME = "rigma-dsh-mcp.yaml"
_SDK_REL = ("python", "sdk", "src")
_CLI_REL = ("python", "sdk-runtime", "node_modules", ".bin", "dsh.CMD")

# The endpoint and the model id, handed to the runner so ITS `patch_file` can
# declare the pi-ai route. They travel through the environment because the
# runner's call site is fixed: `_dsh_runner.py:605` passes only
# `(context_window, max_tokens, scratch)`, and a hand-declared pi-ai route must
# name its endpoint and list its models (`llm-pi-ai/src/catalog.ts:884-887`).
# Neither value is a secret — the endpoint is Rigma's own loopback server and
# the model id is the one the user picked — so unlike `DEEPSEEK_API_KEY` these
# need no place in `harness_env`'s allowlist; they are set below, not inherited.
_BASE_URL_ENV = "RIGMA_DSH_BASE_URL"
_MODEL_ENV = "RIGMA_DSH_MODEL"


def home() -> Path | None:
    """The DSH checkout, or None when there is not one here."""
    raw = (os.environ.get("RIGMA_DSH_HOME") or "").strip() or _DEFAULT_HOME
    path = Path(raw)
    return path if path.is_dir() else None


def sdk_src() -> Path | None:
    """The directory that has to be on the child's PYTHONPATH, or None."""
    root = home()
    path = root.joinpath(*_SDK_REL) if root else None
    return path if path is not None and path.is_dir() else None


def dsh_bin() -> Path | None:
    """The runnable CLI. Passing this bypasses the separate runtime-bin package."""
    root = home()
    path = root.joinpath(*_CLI_REL) if root else None
    return path if path is not None and path.is_file() else None


def available() -> bool:
    """Whether a turn can be handed over at all: source AND CLI, or neither."""
    return sdk_src() is not None and dsh_bin() is not None


# WHY CONTINUITY IS A PROCESS, NOT A SESSION ID — read before changing `_pool`.
#
# Measured 2026-09-21 against 0.1.6-alpha.2: `RunResult.session_id` exists, but a
# session can only be continued by the PROCESS that created it. A second `run()`
# on one harness resumes correctly — the follow-up request carried the first
# turn's history, verified from the wire — while a second PROCESS handed that id
# dies with `JsonRpcError: session "..." already exists`. The cause is upstream:
# the SDK's server resolves a session from an IN-MEMORY map and only on a miss
# calls `agents.create`, which refuses an id already on disk
# (`packages/sdk/server/src/server.ts`, `getOrCreateSession`). The TypeScript
# layer has a real resume and the CLI exposes it as `--session-id`, but
# `DeepSeekHarnessConfig` has no field for it.
#
# So the handle is NOT passed through `state`: storing one would guarantee that
# every turn after the first fails, which is strictly worse than starting fresh,
# because a turn that dies teaches the model nothing. Continuity comes from the
# pooled runner outliving a turn instead — see `_pool` below, which is where this
# is actually implemented. Nothing reads this comment; it is here so the next
# person does not "fix" continuity by putting the id back in `state`.


def backend_version() -> str:
    """The version that would MOVE under Rigma, or "" when it cannot say.

    The CLI's own `--version` first: measured 2026-09-21 against 0.1.6-alpha.2, it
    prints a stable semver that only changes on a release, which is exactly what
    drift detection needs. (The earlier claim that a checkout has no version
    command was wrong — `dsh.CMD --version` answers.)

    `git describe` only as a fallback, because it is the wrong SHAPE for this:
    measured, it returns `dsh-v0.1.5-rc.2-1687-gddefc45fbc-dirty` — the commit
    count moves on every commit and `-dirty` is permanent on a working checkout,
    so a pinned value could never match it and every turn would report drift.
    Useful when there is no CLI to ask, which is the only reason it is still here.

    Never raises — this runs from a menu.
    """
    root = home()
    if root is None:
        return ""
    cli = root.joinpath(*_CLI_REL)
    if cli.is_file():
        try:
            out = subprocess.run([str(cli), "--version"], capture_output=True,
                                 text=True, timeout=20)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip().splitlines()[0].strip()
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "describe", "--tags", "--always", "--dirty"],
            capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


# THE DSH HALF OF THE DRIFT NOTICE, mirroring `harness_mcode._drift_notice`. That
# one existed and this one did not, which is why a checkout that had moved from
# 0.1.6-alpha.2 to 0.2.0-rc.2 could break every turn without a single line
# saying so: `harness.conformance` knew, but only a person who ran
# `rigma harness` would ever ask. `drift` is True/False/None for the same reason
# `conformance` says so — a backend that will not answer its version is UNKNOWN,
# and unknown must be reported as neither agreement nor drift.
#
# Once per process, even when the probe fails, so a broken `--version` cannot
# turn into one notice per turn.
_DRIFT_SAID = False


def _version_key(text: str) -> tuple:
    """A comparable key for a version string, or `()` when it is not one.

    Deliberately small, and NOT a lexical compare: `"0.10.0" < "0.9.0"` is true
    as text and false as a version. A pre-release also sorts BELOW its release
    (`0.2.0-rc.2` < `0.2.0`), which is the standard rule and the one that matters
    here — a checkout sitting on a release candidate must not read as newer than
    the release it precedes.

    `()` means "not a version I can order", and every caller declines to compare
    rather than guess, because a wrong "this build is too old" is worse than the
    plain drift sentence it would have replaced.
    """
    main, _, pre = str(text).strip().partition("-")
    parts = main.split(".")
    if not parts or not all(p.isdigit() for p in parts):
        return ()
    # (numbers, pre-release) — a release outranks any of its pre-releases.
    if not pre:
        return (tuple(int(p) for p in parts), (1, ()))
    return (tuple(int(p) for p in parts),
            (0, tuple((0, int(p)) if p.isdigit() else (1, p)
                      for p in pre.split("."))))


def _drift_notice() -> TurnEvent | None:
    """One line, once per process, when the installed build is not `VERIFIED`.

    Never raises — this runs inside a turn, and a version check must not be able
    to fail one. The wording names the FATAL edge when the installed build is
    provably below the matrix's `dsh_min`, because that is the case where the
    turn is expected to die rather than merely degrade, and a person reading the
    transcript deserves the difference. When the versions cannot be ordered the
    plain drift sentence is used — an unproven claim is not worth making.
    """
    global _DRIFT_SAID
    if _DRIFT_SAID or not VERIFIED:
        return None
    _DRIFT_SAID = True          # once per process, even if the probe fails
    try:
        have = str(backend_version() or "").strip()
    except Exception:
        return None
    if not have or have == VERIFIED.strip():
        return None
    low, high = _compat.supported_band()
    have_key = _version_key(have)
    low_key, high_key = _version_key(low), _version_key(high)
    if have_key and low_key and have_key < low_key:
        return TurnEvent("notice", text=(
            f"DSH {have} is OLDER than the oldest build this adapter supports "
            f"({low}); it was measured against {VERIFIED}. The generated "
            f"profile patch is the wrong shape for it, so this turn may not "
            f"reach the model at all — run `rigma harness` for the detail."))
    if have_key and high_key and have_key > high_key:
        return TurnEvent("notice", text=(
            f"DSH {have} is NEWER than the newest build this adapter supports "
            f"({high}); it was measured against {VERIFIED}. Tool calls can go "
            f"missing from the transcript while the reply still arrives — run "
            f"`rigma harness` for the detail."))
    return TurnEvent("notice", text=(
        f"DSH {have} is not the build this adapter was measured against "
        f"({VERIFIED}). Tool calls can go missing from the transcript while "
        f"the reply still arrives — run `rigma harness` for the detail."))


def data_home() -> Path:
    """Where DSH keeps its OWN sessions and profile state.

    NOT the checkout. DSH writes session logs under `dsh_home`, so pointing it at
    the source tree does two bad things: it litters an install Rigma does not own,
    and it makes sessions collide across runs — a turn whose id already exists is
    RESUMED rather than run, so the model is never called and the turn comes back
    empty. Measured 2026-09-21: two live tests passed alone and failed in the full
    suite for exactly that reason. Rigma-owned, beside Rigma's own state.
    """
    from . import runtime
    path = runtime.rigma_home() / "dsh"
    path.mkdir(parents=True, exist_ok=True)
    return path


def capability_patch() -> str:
    """The shipped patch that gives DSH the capabilities sdk-minimal omits.

    Rigma boots DSH with `profile="sdk-minimal"`, which is a standalone Cordis
    tree whose only model-facing tools are two persistent shells — no goals, no
    subagents, no todos, no skills, no plan mode, no filesystem tools, and no
    compaction. This file inserts them. Read it before changing it; it explains
    why a patch is used instead of switching to `profile="sdk"`.

    Read from the PACKAGE, not from the source tree, because the wheel ships it
    and the installed Rigma has no checkout to point at. Returns "" when it
    cannot be found, which leaves DSH exactly as it was rather than failing the
    turn: a missing capability patch is a smaller loss than no harness at all.
    """
    try:
        from importlib import resources

        path = Path(str(resources.files("rigma").joinpath(
            "data/dsh/agent-capabilities.patch.yml")))
    except Exception:
        return ""
    return str(path) if path.is_file() else ""

def skills_patch_file(tmpdir) -> str:
    """Point DSH's skill provider at the skills Rigma's own UI writes.

    WHY THIS IS NEEDED, and why the capability patch alone was not enough.

    `agent-capabilities.patch.yml` mounts `dsh-skill-filesystem`, which makes the
    `skill` tool exist. It does not make Rigma's skills REACHABLE, because that
    provider scans roots of its own choosing and Rigma's are not among them:

        <dshHome>/skills        rank 400   -> ~/.rigma/dsh/skills
        <agentsHome>/skills     rank 500   -> ~/.agents/skills

    Rigma writes to `~/.rigma/skills` (rigma.skills.skills_dir). So the Skills
    page and the DSH agent were two disconnected stores: a skill authored in the
    UI was invisible to every harness turn, and nothing anywhere said so — the
    tool was present and simply never found anything.

    `customSkillDirs` is the provider's documented field for extra roots and it
    ranks 300, ABOVE both user roots, so Rigma's directory wins a name collision
    against a skill the user put in ~/.rigma/dsh/skills by hand.

    Generated rather than shipped, because the path is absolute and depends on
    the user's home; the shipped capability patch cannot carry it. Returns "" when
    the directory does not exist yet, which leaves DSH exactly as it was rather
    than adding a root that cannot resolve.
    """
    try:
        from .skills import skills_dir

        d = Path(skills_dir())
    except Exception:
        return ""
    if not d.is_dir():
        return ""
    path = Path(tmpdir) / _SKILLS_PATCH_NAME
    # `config:` REPLACES the row's whole config, so `includeDefaultRoots` is
    # restated: dropping it would turn off the project and user roots, and a
    # repository's own .dsh/skills would stop being found. Only the added root is
    # new; everything the provider did before must keep working.
    path.write_text(
        "# Generated per runtime: points DSH's skill provider at Rigma's skills.\n"
        "# A patch row REPLACES the whole config, so `includeDefaultRoots` is\n"
        "# restated rather than assumed.\n"
        "- id: skill-filesystem\n"
        "  config:\n"
        "    includeDefaultRoots: true\n"
        "    customSkillDirs:\n"
        f"      - {d}\n",
        encoding="utf-8",
    )
    return str(path)


def mcp_patch_file(tmpdir, cwd=None) -> str:
    """Point DSH at Rigma's own MCP server, so its tools reach the agent.

    THE ASYMMETRY THIS CLOSES. mcode has received Rigma's MCP server since
    `harness_mcode.ensure_mcp`, which writes an `mcp.json` naming four tools:
    `search_my_documents`, `remember`, `recall`, `undo_last_change`. DSH got
    nothing — `patch_file` passes no MCP configuration and no shipped profile
    mounts `dsh-mcp-client` — so a DSH turn could not search the user's indexed
    documents or remember anything, and NOTHING SAID SO. A capability menu that
    lists what a backend CAN do, with no line for the four tools one backend has
    and the other lacks, is the same class of defect as the plan-mode claim.

    Generated rather than shipped, for the same reason as `skills_patch_file`:
    `command` must be an ABSOLUTE interpreter path (`sys.executable`), because a
    bare `python` may not be the interpreter that has Rigma installed, and the
    path depends on this machine. It also carries the workspace, which is the
    chat's directory and moves from turn to turn.

    WHY THE ENV MATTERS. `dsh-mcp-client` merges this `env` over a SCRUBBED
    ambient environment, so the two variables Rigma's server needs must be
    passed here rather than exported: `RIGMA_MCP_ALLOW_CODE` (the server is
    pessimistic — `undo_last_change` does not exist without it) and
    `RIGMA_MCP_WORKSPACE` (passed, never guessed; a tool that silently operated
    on the wrong directory is worse than one that refused). DSH scrubs ambient
    secrets for the same reason Rigma's own `_env` does, so relying on the
    ambient environment would work on this machine and fail on a clean one.

    Registered ONLY when there is something to offer, matching mcode's gate: an
    MCP server with an empty roster still costs a process launch, and DSH starts
    a temporary probe process before the serving one. `failOnStartupError` is
    left at its default `false` deliberately — a broken Rigma MCP server must
    cost the four tools, not the whole turn.

    Returns "" when there is nothing to offer or the spec cannot be built, which
    leaves DSH exactly as it was rather than adding a row that cannot work.
    """
    try:
        from . import mcp_server
        from .harness_mcode import _mcp_spec

        if not mcp_server.offered(ws=cwd, code=True):
            return ""
        spec = _mcp_spec(cwd)
    except Exception:
        return ""

    # JSON string literals are valid YAML scalars, so `json.dumps` is the safe way
    # to embed an absolute Windows path (backslashes) and the env mapping without
    # hand-rolling quoting. The env block is emitted as one flow-style map.
    path = Path(tmpdir) / _MCP_PATCH_NAME
    env = json.dumps({str(k): str(v) for k, v in (spec.get("env") or {}).items()})
    args = json.dumps([str(a) for a in (spec.get("args") or [])])
    path.write_text(
        "# Generated per runtime: mounts Rigma's own MCP server into DSH.\n"
        "# `serverName` becomes the tool prefix, so these arrive as\n"
        "# mcp__rigma__search_my_documents and so on.\n"
        "#\n"
        "# THE `insert:` KEY IS LOAD-BEARING. A patch list is a list of OPERATIONS,\n"
        "# and a bare row is read as a REPLACE — which DSH answers with\n"
        "# `patch: entry \"mcp-rigma\" not found`, then drops the whole overlay and\n"
        "# still exits 0. Written that way, this file silently gave DSH none of\n"
        "# Rigma's tools while the capability menu said it had them. Verified by\n"
        "# `dsh --profile sdk-minimal --dump-config --patch <this file>`, which needs\n"
        "# no model: with `insert:` the row appears in the composed tree, without it\n"
        "# the command warns and the row is absent.\n"
        "- insert:\n"
        "  - id: mcp-rigma\n"
        "    name: '@deepseek-ai/dsh-mcp-client'\n"
        "    config:\n"
        "      transport: stdio\n"
        "      serverName: rigma\n"
        f"      command: {json.dumps(str(spec.get('command') or ''))}\n"
        f"      args: {args}\n"
        f"      env: {env}\n",
        encoding="utf-8",
    )
    return str(path)


def patch_file(context_window: int, max_tokens: int, tmpdir,
               base_url: str = "", model: str = "") -> Path:
    """Write the YAML patch that makes DSH talk to Rigma's OpenAI server.

    WHY THIS NO LONGER SETS `protocol`, AND NO LONGER PATCHES `llm-deepseek`.

    Measured against 0.1.6-alpha.2, `protocol: chat-completions` was the whole
    point of this file: the DeepSeek adapter declared `protocol` as a schema
    field (`packages/llm/llm-deepseek/src/config.ts:81` at
    `dsh-v0.1.6-alpha.2`) and defaulted it to `messages`, so restating it was
    what stopped DSH POSTing `/v1/messages` at an OpenAI-compatible server.

    DSH 0.2.0-rc.2 REMOVED that field and now REFUSES the key outright:

        if (Object.hasOwn(config, 'protocol')) {
          throw new Error('llm-deepseek: protocol is not configurable; ...')
        }

    (`packages/llm/llm-deepseek/src/config.ts:206-208`), and the adapter's own
    spec pins the refusal — `tests/dynamic-config.spec.ts`: "refuses a stored
    protocol=... when the adapter mounts". The throw is reachable from a YAML
    row: the config schema preserves unknown keys (measured — schemastery's
    `z.object` passes `protocol` straight through), and `plainOptions` is a
    bare `Object.fromEntries(Object.entries(config))`, not a whitelist. So a row
    carrying `protocol` fails to MOUNT, the profile fails to BOOT, and every
    turn dies before it reaches the model. `chat-completions` also no longer
    exists anywhere under `packages/llm/*/src`: the 0.2.0 DeepSeek adapter is
    Messages-only.

    The OpenAI-compatible protocol moved to `@deepseek-ai/dsh-llm-pi-ai`
    (`packages/llm/llm-pi-ai/src/provider.ts:48` — `'openai-completions'`),
    which `sdk-minimal` does NOT mount. So this file now does two things:

    * DISABLES the `llm-deepseek` row, because two rows must not claim one
      provider route.
    * INSERTS a hand-declared pi-ai route named `deepseek-official` — the
      provider id the Python SDK defaults to
      (`python/sdk/src/deepseek_harness/api.py:22`) and the id the SDK server
      resolves at initialize (`packages/sdk/server/src/server.ts:296-298`).
      That id is load-bearing: `initialize` refuses any provider it cannot find
      a registered adapter for.

    WHY THE ENDPOINT AND THE MODEL ID ARE PARAMETERS. `deepseek-official` is not
    a route pi-ai ships, so its models must be listed in configuration: a route
    the installed catalog does not describe and that lists no models is refused
    at mount (`packages/llm/llm-pi-ai/src/catalog.ts:884-887`). The runner's
    call site (`_dsh_runner.py:605`) passes only the window and the token
    budget, so `drive_turn` hands the other two to the child through
    `_BASE_URL_ENV`/`_MODEL_ENV`; the arguments win when given.

    With either missing the route cannot be declared at all, so this writes a
    BOOTABLE-BUT-DEGRADED row instead: the DeepSeek adapter's own Messages
    transport, no `protocol` key. That reaches the wrong endpoint for an
    OpenAI-compatible server, which is a smaller loss than a profile that cannot
    boot — the same trade `capability_patch` makes above.
    """
    base = str(base_url or os.environ.get(_BASE_URL_ENV) or "").strip()
    mid = str(model or os.environ.get(_MODEL_ENV) or "").strip()
    window, tokens = int(context_window), int(max_tokens)
    path = Path(tmpdir) / _PATCH_NAME
    # JSON string literals are valid YAML scalars, so `json.dumps` is the safe
    # way to embed a URL or a model id (backslashes, colons, quotes) — the same
    # reasoning `mcp_patch_file` records for its absolute paths.
    header = (
        "# Generated per turn. Read `patch_file`'s docstring before changing\n"
        "# this: `protocol` is FATAL on DSH >= 0.2.0-rc.2, and the route below\n"
        "# exists because the DeepSeek adapter is Messages-only now.\n"
    )
    if not base or not mid:
        path.write_text(
            header
            + "# DEGRADED: no endpoint and/or model id reached this process, so\n"
            + "# the pi-ai route cannot be declared (a route the catalog does not\n"
            + "# describe must list its models). This row boots but speaks\n"
            + "# Messages, which an OpenAI-compatible server does not serve.\n"
            + "- id: llm-deepseek\n"
            + "  config:\n"
            + "    apiKeyEnv: DEEPSEEK_API_KEY\n"
            + f"    defaultContextWindow: {window}\n"
            + f"    maxTokens: {tokens}\n",
            encoding="utf-8",
        )
        return path
    path.write_text(
        header
        + "- id: llm-deepseek\n"
        + "  disabled: true\n"
        + "- insert:\n"
        + "  - id: llm-pi-ai\n"
        + "    name: '@deepseek-ai/dsh-llm-pi-ai'\n"
        + "    config:\n"
        + "      providers:\n"
        + "        deepseek-official:\n"
        + "          displayName: Rigma\n"
        + "          apiKeyEnv: DEEPSEEK_API_KEY\n"
        + "          api: openai-completions\n"
        + f"          baseURL: {json.dumps(base)}\n"
        # THE OUTPUT-CAP SPELLING IS NOT COSMETIC. pi-ai accepts two
        # (`packages/llm/llm-pi-ai/src/catalog.ts:121-124` —
        # `max_completion_tokens` and `max_tokens`) and defaults to
        # `max_completion_tokens`, which a llama-server / OpenAI-compatible
        # endpoint ignores: measured, the request carried no `max_tokens` at all
        # and the server fell back to its own default. Naming the spelling is
        # what makes Rigma's token budget reach the wire.
        + "          compat:\n"
        + "            maxTokensField: max_tokens\n"
        + f"          defaultContextWindow: {window}\n"
        + f"          defaultMaxTokens: {tokens}\n"
        + "          models:\n"
        + f"            - id: {json.dumps(mid)}\n"
        + f"              name: {json.dumps(mid)}\n"
        + f"              contextWindow: {window}\n"
        + f"              maxTokens: {tokens}\n",
        encoding="utf-8",
    )
    return path


def _runner_argv() -> list[str]:
    """The child command.

    A seam, and the one place the entry point is named: tests point this at a
    script that prints canned NDJSON, so the translation is testable without a
    DSH install and without a network.
    """
    return [sys.executable, "-m", "rigma._dsh_runner"]


@dataclass
class _Run:
    """State the reader loop and the cleanup path both need to see."""

    proc: subprocess.Popen | None = None
    hard: bool = False  # timed out: kill, do not ask nicely
    done: bool = False
    # The outcome of `kill_tree` (a truthy `KillResult` when the tree is
    # confirmed gone), or `True` when there was nothing running to kill, or
    # `None` when there was no process to ask. `kill_tree` cannot always reach
    # the Node grandchild — `taskkill /T` is the only thing that does, and it can
    # be refused — and the fallback still ends the turn either way, so without
    # this the timeout message asserts a kill that may not have happened while
    # the agent keeps holding VRAM. A `KillResult` is bool-compatible, so the
    # truthiness test below is unchanged; its `attempted` field is what lets the
    # message tell "not tried" from "tried and not confirmed".
    tree_killed: _harness.KillResult | bool | None = None
    # R5-STEPTEXT: whether this turn has already put any prose on screen.
    #
    # The `done` handler below treats an empty `done` as "the model call failed",
    # which was sound while `done` was the ONLY carrier of the reply. It is not any
    # more: the runner streams each step's `assistant/message` prose and then sends
    # `done` carrying only the part that was not already streamed — so on a normal
    # turn `done` is legitimately EMPTY and the old check would have reported a
    # failed model call on every successful turn. This flag is what tells the two
    # apart.
    spoke: bool = False
    stderr: deque = field(default_factory=lambda: deque(maxlen=400))
    lines: queue.Queue = field(default_factory=queue.Queue)
    cancel: threading.Event | None = None


def _tail(state: _Run) -> str:
    """The last of the child's stderr, so a failure is diagnosable from the event."""
    return "".join(state.stderr).strip()[-2000:]


def _event_for(payload: dict, state: _Run | None = None) -> TurnEvent | None:
    """Translate one runner event, or None when there is nothing to show.

    The runner is the only thing that understands DSH's wire format; this maps
    its already-translated vocabulary onto the seam's. `state` is the one kind
    that carries a STRUCTURED fact — a goal, a todo list, a plan-mode switch, a
    subagent's lifecycle, a token count — so it keeps the backend's own event
    name and payload instead of being flattened into a sentence.

    `state` (the run) is passed so this can RECORD that the turn has spoken. Only
    real prose counts: `thinking` is the model's private reasoning and `notice` is
    the backend's chatter, and neither is a reply that would make an empty `done`
    legitimate.
    """
    kind = str(payload.get("type") or "").strip().lower()
    if kind in ("text", "thinking", "notice"):
        text = str(payload.get("text") or "")
        if not text and kind != "notice":
            return None  # an empty text event is noise, not progress
        if kind == "text" and state is not None:
            state.spoke = True
        return TurnEvent(kind=kind, text=text)
    if kind == "tool":
        args = payload.get("args")
        return TurnEvent(
            kind="tool",
            name=str(payload.get("name") or ""),
            args=args if isinstance(args, dict) else {},
            # The call id, so two calls to one tool in a turn stay two chips.
            # The server falls back to `ev.name` when this is absent, which is
            # exactly the collapse this avoids.
            data={"id": str(payload["id"])} if payload.get("id") else None,
        )
    if kind == "tool_result":
        return TurnEvent(
            kind="tool_result",
            text=str(payload.get("text") or ""),
            name=str(payload.get("name") or ""),
            ok=bool(payload.get("ok", True)),
            data={"id": str(payload["id"])} if payload.get("id") else None,
        )
    if kind == "state":
        data = payload.get("data")
        return TurnEvent(
            kind="state",
            event=str(payload.get("event") or ""),
            data=data if isinstance(data, dict) else {},
        )
    if kind == "error":
        return TurnEvent(kind="error", text=str(payload.get("text") or "DSH error"))
    return None  # unknown kinds are skipped, so the runner can grow new ones

def _start_readers(state: _Run) -> None:
    """Drain both pipes on daemon threads.

    Windows has no selectable pipes, so a blocking read on the parent's thread
    would make the timeout unenforceable. Threads keep the deadline honest.
    """
    proc = state.proc
    assert proc is not None

    def pump_lines() -> None:
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    state.lines.put(line)
        except Exception:
            pass
        finally:
            state.lines.put(None)  # EOF marker

    def pump_stderr() -> None:
        try:
            if proc.stderr is not None:
                for line in proc.stderr:
                    state.stderr.append(line)
        except Exception:
            pass

    threading.Thread(target=pump_lines, daemon=True).start()
    threading.Thread(target=pump_stderr, daemon=True).start()


def _exit_code(state: _Run) -> int | None:
    proc = state.proc
    if proc is None:
        return None
    try:
        return proc.wait(timeout=10)
    except Exception:
        return None


def _read_events(state: _Run, timeout: float) -> Iterator[TurnEvent]:
    """Turn the child's stdout into events, enforcing the turn deadline."""
    deadline = time.monotonic() + max(0.1, float(timeout))
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            state.hard = True
            # Killed HERE, not left to the caller's cleanup, because the outcome
            # decides what this message may claim. `kill_tree` cannot always
            # reach the Node grandchild — `taskkill /T` is the only thing that
            # does, and it can be refused — while `proc.kill()` still ends the
            # turn either way. Reporting "was killed" without asking left the
            # agent running against the model server with VRAM held and nothing
            # in the transcript to say so.
            _stop(state)
            if state.tree_killed:
                how = "and was killed"
            elif getattr(state.tree_killed, "attempted", False):
                # Tried and could not be confirmed. The kill ran, but the
                # evidence stops at the process Rigma holds, so the grandchild
                # may have survived it — say exactly that.
                how = ("— the tree kill was attempted but the DSH agent could "
                       "not be confirmed dead, so it and any subagents it "
                       "started may STILL BE RUNNING and holding the model "
                       "server")
            else:
                how = ("— but only the runner could be signalled, so the DSH "
                       "agent and any subagents it started may STILL BE "
                       "RUNNING and holding the model server")
            yield TurnEvent(
                kind="error",
                text=(f"DSH turn timed out after {timeout:g}s {how}. "
                      f"stderr tail: {_tail(state)}"),
            )
            return
        try:
            line = state.lines.get(timeout=min(remaining, 1.0))
        except queue.Empty:
            continue
        if line is None:
            break
        try:
            payload = json.loads(line)
        except (ValueError, TypeError):
            continue  # a malformed line is skipped; diagnostics live on stderr
        if not isinstance(payload, dict):
            continue
        if str(payload.get("type") or "").strip().lower() == "done":
            state.done = True
            text = str(payload.get("text") or "")
            reason = str(payload.get("finish_reason") or "")
            if text:
                state.spoke = True
                yield TurnEvent(kind="text", text=text)  # the turn's final answer
            elif state.spoke:
                # The reply was already streamed as its own `assistant/message`,
                # and `done` carries only what was left over — nothing. Silence
                # here is the normal case, not a failure.
                pass
            elif reason == "error":
                # DSH reports a failed model call as an empty done, not as an
                # exception. Passing that through as silence would make a dead
                # endpoint look like a turn that simply had nothing to say.
                yield TurnEvent(
                    kind="error",
                    text="DSH turn ended in error with no reply text "
                    "(the model call failed — check the endpoint and model id)",
                )
            else:
                yield TurnEvent(
                    kind="notice",
                    text=f"DSH finished with reason {reason or 'unknown'} and no reply text",
                )
            # The turn is OVER. Return rather than continue: the runtime stays up
            # for the next turn, so waiting for more lines here would spin until
            # the deadline and report a timeout on a turn that had already
            # answered — which is exactly what a pooled runner did before this.
            return
        event = _event_for(payload, state)
        if event is not None:
            yield event

    if state.cancel is not None and state.cancel.is_set():
        # A stop is a NOTICE, not a failure. The person who pressed stop does not
        # need to be told their own action failed, and reporting it as an error
        # would put a red failure in the transcript for the one outcome they
        # chose. Same shape as mcode's, for the same reason.
        yield TurnEvent(kind="notice", text="stopped")
        return
    code = _exit_code(state)
    yield TurnEvent(
        kind="error",
        text=(
            f"DSH runner exited with code {code} without finishing the turn. "
            f"stderr tail: {_tail(state)}"
        ),
    )


def _stop(state: _Run) -> None:
    """Leave no child behind, however the turn ended."""
    proc = state.proc
    if proc is None:
        return
    try:
        if state.hard:
            if proc.poll() is None:
                # The TREE, not the runner: the process Rigma holds is
                # `python -m rigma._dsh_runner`, and the dsh CLI is a Node
                # GRANDCHILD. `proc.kill()` reaches only the runner, whose
                # `finally: live.close()` then never runs — so the agent (and
                # every subagent it spawned) keeps the model server busy and
                # holds VRAM after Rigma says it killed the turn (09-1). The
                # OUTCOME is recorded, not assumed: when taskkill is refused the
                # grandchild is still out there and the message must not claim
                # otherwise.
                state.tree_killed = _harness.kill_tree(proc)
            elif _harness._DETACH_CHILDREN:
                # DR4. The runner exited, but on POSIX its DETACHED group can
                # still hold the Node grandchild: the leader's death does not
                # reap its group, and `_kill_tree`'s killpg reaches it because a
                # detached child's pgid IS its pid. Assuming the tree died with
                # the runner is exactly the orphan B1b exists to prevent. On
                # Windows there is no group to reach and `taskkill /T` on a
                # reaped pid is the pid-reuse hazard DR9 records, so the
                # assumption stays there.
                state.tree_killed = _harness.kill_tree(proc)
            else:
                # Nothing was running to kill, so the tree is gone by definition.
                # Recorded as True rather than left None: `None` has to keep
                # meaning "nobody could tell", which is a different sentence.
                state.tree_killed = True
        elif proc.poll() is None:
            # Not a kill: the runner's own `finally` closes the harness, and that
            # is what reaps the Node child. Terminating first would orphan it.
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass


# -- keeping a runtime alive between turns ------------------------------------
#
# A DSH session can only be continued by the PROCESS that created it. Measured
# 2026-09-21 against 0.1.6-alpha.2: a second `run()` on one harness resumes and
# the follow-up request carries the first turn's history, while a second PROCESS
# handed the same id dies with `JsonRpcError: session "..." already exists`.
# So the runner is NOT spawned per turn — it is pooled per Rigma chat session and
# fed one job per turn, which is what makes continuity exist at all.
#
# Bounded, and every entry is killed at interpreter exit: a leaked entry is a
# leaked Node child, and this is a long-lived server process.

_POOL_MAX = 4
_pool: dict[str, "_Live"] = {}
_pool_lock = threading.Lock()

# R4-SESS-1: which Rigma chats have already had a turn on this server process.
#
# WHY THIS EXISTS. DSH's conversation lives in the runner PROCESS, not in an id
# this side can reopen (`harness_dsh.py` docstring on `state`, and the note
# above). So a fresh runtime for a chat that has already spoken means the agent
# has lost everything it knew — the pool evicted it, the turn before failed, or
# Rigma restarted. Nothing said so, and the transcript still looked continuous,
# which is the part that is actually wrong: the user reads a reply as a
# continuation of a conversation the model can no longer see.
#
# A `notice` is emitted in exactly that case, and ONLY then: a chat's FIRST turn
# also spawns a fresh runtime, and warning about lost context there would be
# false. Bounded like the pool, and never cleared on turn failure — the whole
# point is to remember that this chat had spoken before.
_spoke: set[str] = set()


class _Live:
    """A runner process, its reader threads, and the config it was built for."""

    def __init__(self, proc: subprocess.Popen, run: "_Run", key: tuple) -> None:
        self.proc = proc
        self.run = run
        self.key = key
        # One runtime speaks one NDJSON stream. Two turns writing into it at once
        # would interleave jobs and replies into a stream neither could parse, so
        # the second waits. Rigma turns a session one at a time, so this should
        # never contend — it is here because the failure it prevents is a
        # corrupted stream, which is close to undiagnosable from the outside.
        self.turn_lock = threading.Lock()


def _kill(live: "_Live") -> None:
    live.run.hard = True      # kill the tree; do not wait for a graceful exit
    _stop(live.run)


def _reap_all() -> None:
    with _pool_lock:
        lives = list(_pool.values())
        _pool.clear()
    for live in lives:
        _kill(live)


atexit.register(_reap_all)


def _drop(pkey: str) -> None:
    with _pool_lock:
        live = _pool.pop(pkey, None)
    if live is not None:
        _kill(live)


def forget(session_id: str) -> bool:
    """Stop the runner holding `session_id`'s conversation and forget that the
    chat ever spoke; True when a runner was holding it.

    Owner request 2026-11-02, permanent delete: DSH's conversation lives in the
    pooled runner PROCESS (see `_spoke`), so a deleted chat's agent would
    otherwise keep it in memory until the pool happened to evict it.
    """
    pkey = str(session_id or "").strip()
    if not pkey:
        return False
    with _pool_lock:
        held = pkey in _pool
    _drop(pkey)
    _spoke.discard(pkey)
    return held


def _take(pkey: str, key: tuple) -> "_Live | None":
    """The pooled runner for this chat, if it is alive AND still right for us."""
    with _pool_lock:
        live = _pool.get(pkey)
    if live is None:
        return None
    if live.key != key or live.proc.poll() is not None:
        _drop(pkey)          # wrong endpoint, or dead: not reusable
        return None
    return live


def _spawn(pkey: str, key: tuple, env: dict) -> "_Live":
    run = _Run()
    run.proc = subprocess.Popen(
        _runner_argv(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
        # Detached on POSIX so `kill_tree`'s killpg reaches this runner's group
        # and NOT Rigma's own (which a non-detached child would share).
        **_harness._detached_kwargs(),
    )
    _start_readers(run)
    live = _Live(run.proc, run, key)
    evicted: list[_Live] = []
    with _pool_lock:
        while len(_pool) >= _POOL_MAX:
            victim = next(iter(_pool), None)   # oldest first
            if victim is None:
                break
            evicted.append(_pool.pop(victim))
        _pool[pkey] = live
    for old in evicted:
        _kill(old)                 # killed outside the lock, never held across it
    return live


def drive_turn(
    *,
    base_url: str,
    model: str,
    prompt: str,
    system_prompt: str = "",
    session_id: str = "",
    cwd: str = "",
    max_tokens: int = 4096,
    context_window: int = 32768,
    timeout: float = 1800.0,
    dsh_home: str | None = None,
    state: dict | None = None,
    cancel: threading.Event | None = None,
    permission: str = "full",
) -> Iterator[TurnEvent]:
    """Run one turn on DSH and yield what happened.

    Never raises: a failure arrives as an `error` event, because the caller is a
    tool and a tool that raises teaches the model nothing it can act on.

    `state` is ACCEPTED FOR PROTOCOL CONFORMANCE AND OTHERWISE UNUSED, and this
    docstring used to claim the opposite — that it was "read for the DSH session
    to CONTINUE and written back with the one this turn produced". That was
    never true: nothing in this module reads or writes it, `serve.py` therefore
    always persists an empty backend session for DSH, and the module comment at
    the top of the file already said so. The contradiction is worth naming
    rather than quietly deleting, because the false version is the more
    plausible-sounding one and someone will otherwise "restore" it.

    The parameter must stay regardless: `state` is part of the adapter contract
    every backend implements, and `serve.py` passes it to whichever adapter is
    selected. Removing it is what broke every web turn until 2026-09-21 —
    `TypeError: unexpected keyword argument 'state'` — which is the gap that
    driving the adapter end to end (rather than directly) is what found.

    CONTINUITY DOES NOT COME FROM HERE. It comes from the pooled runner
    outliving a turn: the child process holds the DSH session, so the next turn
    reuses the process and continues the conversation. The SDK has no way to
    open a session it did not create, so there is no id to hand back even if
    one were wanted.

    `permission` is ACCEPTED AND IGNORED. DSH's confinement is its own bundle's
    business — `sdk-minimal` pins the mode — and mapping a Rigma setting onto it
    would be Rigma choosing the agent's policy, which is the line this seam does
    not cross. The argument exists so the contract is one shape for every
    adapter rather than one shape per adapter.

    `cancel` kills the child process, which is the same lever the timeout uses.
    The SDK is BATCH — it reports a whole turn rather than streaming it — so
    there is no per-event boundary at which a cancel could be noticed, and
    killing the process is the only stop that arrives promptly. Verified against
    the real CLI 0.1.6-alpha.2: a cancel at 0.25s returned at 0.35s.
    """
    try:
        root = Path(dsh_home) if dsh_home else home()
        src = root.joinpath(*_SDK_REL) if root else None
        cli = root.joinpath(*_CLI_REL) if root else None
        if src is None or not src.is_dir():
            yield TurnEvent(kind="error", text=f"DSH SDK source not found under {root}")
            return
        if cli is None or not cli.is_file():
            yield TurnEvent(kind="error", text=f"DSH CLI not found under {root}")
            return

        # BEFORE the pool, and before the turn: a checkout that has moved past
        # the pin is the one failure this adapter cannot absorb silently, and it
        # arrives as a notice rather than an error because the turn below may
        # still work. Once per process — see `_drift_notice`.
        drift = _drift_notice()
        if drift is not None:
            yield drift

        # Everything that would make a pooled runtime WRONG for this turn. The
        # patch is deliberately absent: it is per-runtime now, not per-turn, and
        # the runner generates and keeps its own.
        key = (str(root), str(data_home()), str(base_url), str(model),
               str(cwd), int(context_window), int(max_tokens))
        # Keyed by RIGMA's chat session, because that is the conversation and the
        # only name stable across turns. The DSH handle is not known until the
        # first turn answers, and it is the RUNTIME that owns it, not this side —
        # so continuity comes from reusing the process, not from passing an id.
        pkey = str(session_id or "").strip() or f"cwd:{cwd}"
        job = {
            "base_url": base_url,
            "model": model,
            "prompt": prompt,
            "system_prompt": system_prompt,
            "cwd": cwd,
            "max_tokens": int(max_tokens),
            "context_window": int(context_window),
            "dsh_home": str(root),
            "data_home": str(data_home()),
            "patch_path": "",       # the runner owns the patch for its lifetime
            # The capabilities the minimal profile does not mount. Passed as a
            # PATH rather than regenerated in the child so there is exactly one
            # copy of it to keep correct.
            "capability_path": capability_patch(),
            # NOTE: the skills patch is deliberately NOT sent from here. It is
            # generated in the runner, which owns a scratch directory for exactly
            # this kind of file. Passing the chat's `cwd` instead would drop
            # `rigma-dsh-skills.yaml` into the user's own workspace — a file they
            # never asked for, in the directory their project lives in.
        }
        # R3-HARN-6: `os.environ.copy()` handed the agent every secret the owner
        # had exported. AUDIT 13-6 fixed exactly this for mcode and left DSH
        # passing the whole environment, so the same leak survived in the other
        # adapter — DSH's runner spawns a Node child and that child inherits
        # this, and DSH's own shell tools read it. Same shared allowlist now, so
        # the next adapter cannot repeat it.
        from .harness import harness_env
        # `also` is the narrow set DSH cannot start without: the provider key the
        # generated patch names via `apiKeyEnv` (it is the local server's own
        # placeholder, not a cloud secret), and the two Rigma-owned overrides the
        # adapter and its conformance checks read.
        env = harness_env(also=("DEEPSEEK_API_KEY", "RIGMA_DSH_HOME",
                                "RIGMA_MCODE_BIN"))
        # The endpoint and the model id the RUNNER's `patch_file` needs to
        # declare the pi-ai route. Set here rather than inherited: this is the
        # only frame that knows both, and the runner's call site cannot carry
        # them as arguments (see `_BASE_URL_ENV`). Both are Rigma's own, not
        # secrets, so they belong beside `PYTHONPATH` below rather than in the
        # allowlist above.
        env[_BASE_URL_ENV] = str(base_url)
        env[_MODEL_ENV] = str(model)
        # The running rigma's own root comes first, so `-m rigma._dsh_runner`
        # imports this checkout and not an installed copy (see
        # `rigma_import_root`); then the SDK source.
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join(
            [_harness.rigma_import_root(), str(src)] + ([existing] if existing else []))

        live = _take(pkey, key)
        # R4-SESS-1: a FRESH runtime for a chat that has already spoken means the
        # agent's context is gone. Said out loud, because the transcript still
        # looks continuous and nothing else in the turn would reveal it.
        resumed = live is not None
        if live is None:
            live = _spawn(pkey, key, env)
        if not resumed and pkey in _spoke:
            yield TurnEvent(
                kind="notice",
                text=("this agent's earlier context was lost — DSH keeps a "
                      "conversation inside the process that created it, and that "
                      "process is gone (restart, or an earlier turn that did not "
                      "finish). This turn starts a new agent session; Rigma's own "
                      "transcript above is unaffected."),
            )
        _spoke.add(pkey)
        run = live.run
        run.done = False            # per-turn: the reader stops at this turn's
        run.hard = False            # `done`, not at the runtime's first one
        run.cancel = cancel         # so a stop is reported as a stop

        # A watcher PER TURN, and it must end with the turn. The runtime is
        # shared, so a watcher that outlived its turn would leave a thread per
        # turn waiting on an event that will never fire again.
        stop_watch = threading.Event()
        if cancel is not None:
            def _watch_cancel() -> None:
                """The TREE, not the runner: the SDK drives a Node child, and
                killing the Python runner alone leaves that child holding the
                pipes open — the read loop would never see EOF, which turns a
                stop into a hang."""
                while not cancel.wait(0.25):
                    if stop_watch.is_set() or live.proc.poll() is not None:
                        return
                if not stop_watch.is_set():
                    _harness.kill_tree(live.proc)
            threading.Thread(target=_watch_cancel, daemon=True).start()

        live.turn_lock.acquire()
        try:
            assert live.proc.stdin is not None
            live.proc.stdin.write(json.dumps(job) + "\n")
            live.proc.stdin.flush()     # one job per LINE; the runtime stays up
        except (BrokenPipeError, OSError):
            pass  # the child died on startup; the exit path below reports why
        try:
            yield from _read_events(run, timeout)
        finally:
            stop_watch.set()
            # A turn that did not finish leaves the runtime in a state we cannot
            # vouch for — a killed child, or a session mid-prompt. Drop it, so
            # the next turn starts clean instead of writing into the wreckage.
            # `hard` catches the timeout, which sets it before yielding its error
            # and would otherwise leave a live child with no turn to serve.
            if not run.done or run.hard:
                _drop(pkey)
            live.turn_lock.release()
    except Exception as exc:
        yield TurnEvent(
            kind="error", text=f"DSH turn could not start: {type(exc).__name__}: {exc}"
        )
