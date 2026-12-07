"""C3: `--reasoning-effort` reaches only a build whose own `--help` lists it.

The PrismML fork has had the flag since 87268f77 and mainline has it by b13037;
b9867 has no such string, and `llama-server` exits in argparse on an unknown
argument (`error: invalid argument: --reasoning-effort`), so sending it there
breaks every launch, not just the ones that asked for the lever. The old gate
guessed "is this the fork?" from declared types, which was wrong both ways: a
fork older than the flag was a false positive, and the b13037 pin a false
negative. The build is now asked.

THE SAFETY PROPERTY: the answer used to build the argv comes from the engine
that will actually launch. It is frozen onto the plan at the moment the binary
is chosen (`server_ops.engine_binary_for_plan`), and `RunPlan.server_args` reads
only the frozen value — it never re-asks. Re-asking is the bug these tests exist
for: `_registered_engine_for` needs the model on disk, and on a first run
`ensure_model` puts it there AFTER the binary was chosen.

These tests assert on the built argv and never launch an engine.
"""
from __future__ import annotations

import subprocess

import pytest
from pydantic import ValidationError

from rigma import engine_caps, engine_registry, runtime, server_ops, spec_decode
from rigma.models import ComboFlags, GgufFile, RunPlan

# Ternary-Bonsai-2-27B-PQ2_0: needs the fork's private type 142.
BONSAI = {0: 1, 30: 1, 142: 100}
# An ordinary mainline histogram.
SMOL = {0: 1, 8: 12, 11: 40, 20: 5}

WITH_FLAG = frozenset({"--reasoning-effort", "--spec-type"})
WITHOUT_FLAG = frozenset({"--spec-type"})


class _Idx:
    def __init__(self, counts, complete=True, arch=""):
        self.type_counts = counts
        self.types_complete = complete
        self.arch = arch


@pytest.fixture
def home(monkeypatch, tmp_path):
    """A RIGMA_HOME whose models/ dir starts EMPTY — a genuine first run."""
    h = tmp_path / "rigma"
    (h / "models").mkdir(parents=True)
    monkeypatch.setattr(server_ops, "rigma_home", lambda: h)
    return h


def _help(monkeypatch, by_exe: dict):
    """What each binary's `--help` lists; a binary not named cannot be asked."""
    def caps(exe):
        flags = by_exe.get(str(exe))
        return spec_decode.EngineSpecCaps(
            server_exe=str(exe), flags=flags,
            spec_types=frozenset({"draft-dflash"}) if flags is not None else None)
    monkeypatch.setattr(engine_caps, "help_caps", caps)


def _pinned(monkeypatch, tmp_path):
    """The pin fallback must not download: stub `ensure_engine`."""
    pinned = tmp_path / "pinned-llama-server.exe"
    pinned.write_bytes(b"fake")
    monkeypatch.setattr(runtime, "ensure_engine", lambda backend, os_name: pinned)
    return pinned


def _plan(**fl):
    return RunPlan(model_slug="m",
                   gguf=GgufFile(repo="r", file="model.gguf", bytes=1,
                                 quant="Q4"),
                   backend="vulkan", flags=ComboFlags(ctx=4096, **fl),
                   origin="calculator")


def _register(monkeypatch, tmp_path, *, name="prism", types=range(144),
              known=True, backend="vulkan"):
    monkeypatch.setattr(engine_registry, "registry_path",
                        lambda home=None: tmp_path / "engines-custom.json")
    exe = tmp_path / "llama-server.exe"
    exe.write_bytes(b"fake")
    engine_registry.register(engine_registry.CustomEngine(
        name=name, path=str(exe), backend=backend,
        source="PrismML-Eng/llama.cpp branch 'prism'",
        types=list(types), types_known=known))
    return exe


def _types(monkeypatch, counts, complete=True):
    import rigma.gguf_meta as gm
    monkeypatch.setattr(gm, "read_tensor_index", lambda p: _Idx(counts, complete))


def _on_disk(home):
    (home / "models" / "model.gguf").write_bytes(b"not a real gguf")


def test_effort_emitted_for_a_registered_build_that_lists_it(home, monkeypatch,
                                                             tmp_path):
    _pinned(monkeypatch, tmp_path)
    fork = _register(monkeypatch, tmp_path)
    _help(monkeypatch, {str(fork): WITH_FLAG})
    _types(monkeypatch, BONSAI)
    _on_disk(home)
    plan = _plan(reasoning_effort="high")
    exe, rec = server_ops.engine_binary_for_plan(plan, "windows")
    assert rec["kind"] == "registered"
    args = plan.server_args("/m", 11500)
    assert args[args.index("--reasoning-effort") + 1] == "high"


def test_effort_emitted_on_a_pin_that_lists_it(home, monkeypatch, tmp_path):
    """b13037 has the flag; the fork guess withheld it from every pinned launch."""
    pin = _pinned(monkeypatch, tmp_path)
    _help(monkeypatch, {str(pin): WITH_FLAG})
    _types(monkeypatch, SMOL)
    _on_disk(home)
    plan = _plan(reasoning_effort="xhigh")
    server_ops.engine_binary_for_plan(plan, "windows")
    args = plan.server_args("/m", 11500)
    assert args[args.index("--reasoning-effort") + 1] == "xhigh"


def test_effort_never_emitted_on_a_pin_without_it(home, monkeypatch, tmp_path):
    """b9867's help has no such flag, so the argv must not either."""
    pin = _pinned(monkeypatch, tmp_path)
    _help(monkeypatch, {str(pin): WITHOUT_FLAG})
    _types(monkeypatch, BONSAI)
    _on_disk(home)
    plan = _plan(reasoning_effort="high")
    exe, rec = server_ops.engine_binary_for_plan(plan, "windows")
    assert rec["kind"] == "pinned"
    assert "--reasoning-effort" not in plan.server_args("/m", 11500)


def test_first_run_pin_keeps_its_own_flags_when_the_file_appears_later(
        home, monkeypatch, tmp_path):
    """THE VERIFIER'S REPRODUCTION, as a regression test.

    model absent -> engine chosen (the pin, because the header cannot be read) ->
    `ensure_model` makes the file appear -> argv built. The argv must still
    describe the PIN, not the fork the file would now select.
    """
    pin = _pinned(monkeypatch, tmp_path)
    fork = _register(monkeypatch, tmp_path)
    _help(monkeypatch, {str(pin): WITHOUT_FLAG, str(fork): WITH_FLAG})
    _types(monkeypatch, BONSAI)
    plan = _plan(reasoning_effort="high")

    assert not (home / "models" / "model.gguf").exists()
    exe, rec = server_ops.engine_binary_for_plan(plan, "windows")
    assert rec["kind"] == "pinned" and plan.engine_flags == WITHOUT_FLAG

    _on_disk(home)
    # a re-ask NOW would name the fork — the stale answer
    assert server_ops._registered_engine_for(plan.gguf, plan.backend).exe == fork

    assert "--reasoning-effort" not in plan.server_args("/m", 11500)


def test_effort_absent_by_default(home, monkeypatch, tmp_path):
    """No level asked for -> no flag -> the engine's own template default."""
    pin = _pinned(monkeypatch, tmp_path)
    _help(monkeypatch, {str(pin): WITH_FLAG})
    _types(monkeypatch, SMOL)
    _on_disk(home)
    plan = _plan()
    server_ops.engine_binary_for_plan(plan, "windows")
    assert "--reasoning-effort" not in plan.server_args("/m", 11500)


def test_default_means_keep_the_template_default(home, monkeypatch, tmp_path):
    """`default` is the engine's own sentinel for 'erase the kwarg'; Rigma must
    translate it to omission rather than passing the literal through."""
    pin = _pinned(monkeypatch, tmp_path)
    _help(monkeypatch, {str(pin): WITH_FLAG})
    _types(monkeypatch, SMOL)
    _on_disk(home)
    plan = _plan(reasoning_effort="default")
    server_ops.engine_binary_for_plan(plan, "windows")
    assert "--reasoning-effort" not in plan.server_args("/m", 11500)


def test_a_build_that_cannot_be_asked_does_not_get_the_flag(home, monkeypatch,
                                                            tmp_path):
    """Unanswered is not a licence to emit: the flag is fatal where it is missing."""
    _pinned(monkeypatch, tmp_path)
    _help(monkeypatch, {})
    _types(monkeypatch, SMOL)
    _on_disk(home)
    plan = _plan(reasoning_effort="high")
    server_ops.engine_binary_for_plan(plan, "windows")
    assert plan.engine_flags is None
    assert "--reasoning-effort" not in plan.server_args("/m", 11500)


def test_a_plan_that_never_chose_an_engine_omits_the_flag(home, monkeypatch):
    """No freeze means no engine has been chosen yet — a `--dry-run` preview, or
    any caller that skipped the seam."""
    _types(monkeypatch, BONSAI)
    args = _plan(reasoning_effort="high").server_args("/m", 11500)
    assert "--reasoning-effort" not in args


def test_the_frozen_flags_survive_a_calibration_copy(home, monkeypatch, tmp_path):
    """`auto_calibrate` and `run_sweep` rebuild the plan with `model_copy`, which
    must carry the frozen flags — otherwise the sweep's argv would lose the flag
    the launch will have."""
    _pinned(monkeypatch, tmp_path)
    fork = _register(monkeypatch, tmp_path)
    _help(monkeypatch, {str(fork): WITH_FLAG})
    _types(monkeypatch, BONSAI)
    _on_disk(home)
    plan = _plan(reasoning_effort="high")
    server_ops.engine_binary_for_plan(plan, "windows")
    trial = plan.model_copy(update={
        "flags": plan.flags.model_copy(update={"ctx": 8192})})
    assert trial.engine_flags == WITH_FLAG
    assert "--reasoning-effort" in trial.server_args("/m", 11500)


def test_dflash2_is_sent_as_its_own_type_only_to_a_build_that_has_it():
    """b13037 runs a DFlash2 draft as plain DFlash under `draft-dflash`."""
    plan = _plan(spec_type="draft-dflash2", spec_draft="d.gguf")
    plan.engine_spec_types = frozenset({"draft-dflash", "draft-dflash2"})
    args = plan.server_args("/m", 11500)
    assert args[args.index("--spec-type") + 1] == "draft-dflash2"
    plan.engine_spec_types = frozenset({"draft-dflash"})
    args = plan.server_args("/m", 11500)
    assert args[args.index("--spec-type") + 1] == "draft-dflash"


def test_unknown_level_rejected():
    with pytest.raises(ValidationError):
        ComboFlags(ctx=4096, reasoning_effort="ultra")


class _Proc:
    pid = 4242

    def __init__(self, dead: bool):
        self._dead = dead

    def poll(self):
        return 1 if self._dead else None

    def terminate(self):
        pass

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


def test_an_engine_failure_is_fatal_after_one_launch(tmp_path, monkeypatch):
    """With the flag sent only to builds that list it, there is no rejection to
    retry around: a death is reported, and the engine is launched once."""
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path / "rigma"))
    argv_seen = []

    def fake_popen(argv, **kw):
        argv_seen.append(list(argv))
        kw["stdout"].write("error: failed to load model\n")
        kw["stdout"].flush()
        return _Proc(dead=True)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    plan = _plan(reasoning_effort="high")
    plan.engine_flags = WITH_FLAG
    with pytest.raises(RuntimeError):
        runtime.launch_server(tmp_path / "srv.exe", plan,
                              tmp_path / "m.gguf", 11601, timeout=0.2)
    assert len(argv_seen) == 1
