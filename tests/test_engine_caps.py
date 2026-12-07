"""The build says what it can load: its type table and its architectures.

Measured on the owner's machine (2026-12-07): b13037 takes types 0..43 and knows
qwen4exp; prism-b10743 takes 0..42, 142 and 143 and does not. Choosing by the
declared types alone sent every ordinary model to the fork, and would have sent
a Qwen4 file to a build that cannot load it. No engine is launched here.
"""
from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import pytest

from rigma import _ggml_types, engine_caps, engine_registry, gguf_meta, runtime, server_ops

B13037 = frozenset(list(range(4)) + list(range(6, 31)) + [34, 35] + list(range(39, 44)))
PRISM = frozenset(list(range(4)) + list(range(6, 31)) + [34, 35] + list(range(39, 43))
                  + [142, 143])


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(engine_caps, "_TYPES", {})
    monkeypatch.setattr(engine_caps, "_ARCHS", {})
    monkeypatch.setattr(engine_caps, "_HELP", {})


def _build(tmp_path, name, *, archs=(), lib=b"ggml"):
    d = tmp_path / name
    d.mkdir()
    (d / "llama-server.exe").write_bytes(b"shim")
    (d / "ggml-base.dll").write_bytes(lib)
    # the linker keeps a literal inside a longer one that ends with it
    (d / "llama.dll").write_bytes(b"\0" + b"\0".join(a.encode() for a in archs)
                                  + b"\0tq2_0\0")
    return d / "llama-server.exe"


def _answers(monkeypatch, by_dir: dict):
    """`_ggml_types.py`'s JSON per build directory; counts how often it ran."""
    runs = []

    def run(argv, **kw):
        runs.append(argv)
        table = by_dir[argv[-1].replace("\\", "/").rsplit("/", 2)[-2]]
        return SimpleNamespace(stdout=json.dumps(table) + "\n", returncode=0)
    monkeypatch.setattr(subprocess, "run", run)
    return runs


def test_the_probe_file_is_a_gguf_with_one_out_of_range_tensor(tmp_path):
    p = tmp_path / "probe.gguf"
    p.write_bytes(_ggml_types._gguf_with_bad_type())
    idx = gguf_meta.read_tensor_index(p)
    assert idx.n_tensors == 1 and list(idx.type_counts) == [0x7FFFFFF0]


def test_the_type_table_is_the_builds_own_and_is_asked_once(tmp_path, monkeypatch):
    exe = _build(tmp_path, "b13037")
    runs = _answers(monkeypatch, {"b13037": {"count": 44, "types": sorted(B13037)}})
    t = engine_caps.type_table(exe)
    assert t.count == 44 and 43 in t.types and 4 not in t.types
    engine_caps.type_table(exe)
    assert len(runs) == 1


def test_a_build_that_cannot_be_asked_has_no_table(tmp_path, monkeypatch):
    exe = _build(tmp_path, "old")
    _answers(monkeypatch, {"old": {"error": "no ggml_log_set"}})
    assert engine_caps.type_table(exe) is None
    (tmp_path / "old" / "ggml-base.dll").unlink()
    assert engine_caps.type_table(exe) is None


def test_a_timed_out_probe_is_asked_again(tmp_path, monkeypatch):
    exe = _build(tmp_path, "slow")

    def timeout(argv, **kw):
        raise subprocess.TimeoutExpired(argv, 20)
    monkeypatch.setattr(subprocess, "run", timeout)
    assert engine_caps.type_table(exe) is None
    assert engine_caps._TYPES == {}


def test_an_arch_is_found_even_inside_a_longer_literal(tmp_path):
    exe = _build(tmp_path, "b", archs=("qwen4exp", "qwen35moe"))
    assert engine_caps.knows_arch(exe, "qwen4exp") is True
    assert engine_caps.knows_arch(exe, "q2_0") is True       # stored inside "tq2_0"
    assert engine_caps.knows_arch(exe, "qwen5") is False
    assert engine_caps.knows_arch(exe, "") is None


def test_loads_needs_every_type_and_the_arch(tmp_path, monkeypatch):
    pin = _build(tmp_path, "pin", archs=("qwen35", "qwen4exp"))
    fork = _build(tmp_path, "fork", archs=("qwen35",))
    _answers(monkeypatch, {"pin": {"count": 44, "types": sorted(B13037)},
                           "fork": {"count": 144, "types": sorted(PRISM)}})
    bonsai, qwen4 = [0, 30, 142], [0, 12, 14]
    assert engine_caps.loads(pin, "qwen35", bonsai) is False
    assert engine_caps.loads(fork, "qwen35", bonsai) is True
    assert engine_caps.loads(pin, "qwen4exp", qwen4) is True
    assert engine_caps.loads(fork, "qwen4exp", qwen4) is False
    assert engine_caps.loads(fork, "qwen35", [43]) is False   # a hole in the fork
    assert engine_caps.is_fork(fork) and not engine_caps.is_fork(pin)


def test_an_unaskable_build_is_no_evidence_unless_it_lacks_the_arch(tmp_path,
                                                                     monkeypatch):
    exe = _build(tmp_path, "static", archs=("qwen35",))
    (tmp_path / "static" / "ggml-base.dll").unlink()
    assert engine_caps.loads(exe, "qwen35", [0]) is None
    assert engine_caps.loads(exe, "qwen4exp", [0]) is False


# --- choosing the binary ------------------------------------------------------

def _idx(types, arch):
    return SimpleNamespace(type_counts={t: 1 for t in types}, types_complete=True,
                           arch=arch)


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """The owner's machine: a b13037 pin and a registered prism-b10743, both Vulkan."""
    home = tmp_path / "home"
    (home / "models").mkdir(parents=True)
    (home / "models" / "m.gguf").write_bytes(b"x")
    monkeypatch.setattr(server_ops, "rigma_home", lambda: home)
    monkeypatch.setattr(engine_registry, "registry_path",
                        lambda h=None: tmp_path / "engines-custom.json")
    pin = _build(tmp_path, "pin", archs=("qwen35", "qwen4exp"))
    fork = _build(tmp_path, "fork", archs=("qwen35",))
    _answers(monkeypatch, {"pin": {"count": 44, "types": sorted(B13037)},
                           "fork": {"count": 144, "types": sorted(PRISM)}})
    monkeypatch.setattr(runtime, "installed_engine", lambda b, o: pin)
    monkeypatch.setattr(runtime, "has_engine_asset", lambda b, o: b != "rocm")
    engine_registry.register(engine_registry.CustomEngine(
        name="prism", path=str(fork), backend="vulkan", types=sorted(PRISM),
        types_known=True))
    return SimpleNamespace(pin=pin, fork=fork)


def _pick(monkeypatch, types, arch, backend="vulkan"):
    monkeypatch.setattr(gguf_meta, "read_tensor_index", lambda p: _idx(types, arch))
    return server_ops._registered_engine_for(SimpleNamespace(file="m.gguf"), backend)


def test_the_fork_serves_only_what_the_pin_cannot_load(machine, monkeypatch):
    assert _pick(monkeypatch, [0, 30, 142], "qwen35").exe == machine.fork
    assert _pick(monkeypatch, [0, 12, 14], "qwen35") is None
    assert _pick(monkeypatch, [0, 12, 14], "qwen4exp") is None


def test_a_fork_whose_declared_types_cover_a_file_is_not_given_an_arch_it_lacks(
        machine, monkeypatch, tmp_path):
    """The registry says the fork takes PQ2_0; its library says it predates the
    arch, so nothing registered can load a PQ2_0 Qwen4 file."""
    assert _pick(monkeypatch, [0, 142], "qwen4exp") is None


def test_unpinned_rocm_prefers_a_mainline_build_over_the_fork(machine, monkeypatch,
                                                             tmp_path):
    hip_fork = _build(tmp_path, "hipfork", archs=("qwen35",))
    hip_main = _build(tmp_path, "hipmain", archs=("qwen35", "qwen4exp"))
    _answers(monkeypatch, {"hipfork": {"count": 144, "types": sorted(PRISM)},
                           "hipmain": {"count": 44, "types": sorted(B13037)}})
    for name, exe in (("a-prism-hip", hip_fork), ("b-lemonade", hip_main)):
        engine_registry.register(engine_registry.CustomEngine(
            name=name, path=str(exe), backend="rocm", types_known=False))
    assert _pick(monkeypatch, [0, 12], "qwen35", "rocm").name == "b-lemonade"
    assert _pick(monkeypatch, [0, 142], "qwen35", "rocm").name == "a-prism-hip"
    assert _pick(monkeypatch, [0, 12], "qwen4exp", "rocm").name == "b-lemonade"
    assert server_ops._own_engine("rocm", "windows").name == "b-lemonade"
