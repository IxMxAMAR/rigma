"""Choosing the compute backend, instead of always taking the first one.

`_backend` returned `gpu.backends[0]` and nothing could say otherwise, so an
RX 9070 XT — whose table row has read ["vulkan", "rocm"] all along — could only
ever run Vulkan. ROCm 7 added rocWMMA flash-attention for RDNA4 and the picture
for dense models changed, but rigma had no way to even try it (owner request,
2026-08-21).
"""
import pytest

from rigma.models import CpuInfo, GpuInfo, HardwareProfile
from rigma.resolve import ResolveError, _backend


def _prof(backends, os_name="windows"):
    return HardwareProfile(
        os=os_name, cpu=CpuInfo(cores=16), gpus=[GpuInfo(
            vendor="amd", name="AMD Radeon RX 9070 XT", vram_mb=16304,
            arch="rdna4", slug="amd-radeon-rx-9070-xt-16g", backends=backends)],
        ram_mb=32133, ram_free_mb=20000, disk_free_gb=500.0)


def test_default_is_still_the_first_backend():
    assert _backend(_prof(["vulkan", "rocm"])) == "vulkan"


def test_an_override_the_card_supports_is_honoured():
    assert _backend(_prof(["vulkan", "rocm"]), "rocm") == "rocm"


def test_an_override_the_card_does_not_support_is_refused():
    """Silently falling back would launch Vulkan while the UI said ROCm, and
    the resulting benchmark would be attributed to the wrong backend."""
    with pytest.raises(ResolveError, match="rocm"):
        _backend(_prof(["vulkan"]), "rocm")


def test_no_gpu_still_means_cpu():
    prof = HardwareProfile(os="windows", cpu=CpuInfo(cores=8), gpus=[],
                           ram_mb=8000, ram_free_mb=4000, disk_free_gb=100.0)
    assert _backend(prof) == "cpu"


def test_an_empty_override_means_no_opinion():
    """The UI sends "" for 'whatever you'd normally pick'."""
    assert _backend(_prof(["vulkan", "rocm"]), "") == "vulkan"


def test_linux_skips_a_backend_that_has_no_pinned_build():
    """Runpod is Linux-only, and that is where the card's list and the manifest
    disagree: every NVIDIA row reads ["cuda", "vulkan"] while the pinned
    manifest ships linux/vulkan and linux/cpu and NO cuda. Choosing "cuda" made
    `ensure_engine` raise (runtime.py:278-279) and cli.py's ladder end on the
    CPU floor with the GPU idle."""
    assert _backend(_prof(["cuda", "vulkan"], os_name="linux")) == "vulkan"
    # Windows keeps its CUDA build, so the preference order is untouched there.
    assert _backend(_prof(["cuda", "vulkan"], os_name="windows")) == "cuda"


def test_a_card_with_nothing_pinned_still_answers_the_first():
    """When NO listed backend has a build, the old answer stands — the error
    then names the missing engine instead of the plan silently changing."""
    assert _backend(_prof(["rocm"], os_name="linux")) == "rocm"


def test_linux_takes_a_backend_the_owner_registered_an_engine_for(tmp_path, monkeypatch):
    """(REVIEW-2026-11 placement-5) The manifest pins no linux/cuda build, but a
    user who ran `rigma engine-register --backend cuda` has one. Skipping cuda
    sent a model only that fork can load to the pinned Vulkan build."""
    from rigma import engine_registry
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    prof = _prof(["cuda", "vulkan"], os_name="linux")
    assert _backend(prof) == "vulkan"
    engine_registry.register(engine_registry.CustomEngine(
        name="mycuda", path="/opt/llama-server", backend="cuda"))
    assert _backend(prof) == "cuda"
    # An engine with no declared backend fits any of them; it says nothing
    # about cuda in particular.
    engine_registry.forget("mycuda")
    engine_registry.register(engine_registry.CustomEngine(
        name="anything", path="/opt/llama-server"))
    assert _backend(prof) == "vulkan"


def test_a_backend_only_a_registered_engine_serves_launches_that_engine(
        tmp_path, monkeypatch):
    """(REVIEW-2026-11 regression of placement-5) `_backend` now picks linux/cuda
    because the owner registered a cuda build - but the launch seam only used a
    registered engine when the model was on disk AND its types were scanned, so
    every other launch asked `ensure_engine` for a pinned linux/cuda build that
    does not exist, and `rigma up` fell back to a CPU model instead."""
    from rigma import engine_registry, runtime, server_ops
    from rigma.models import GgufFile
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    exe = tmp_path / "llama-server"
    exe.write_bytes(b"")
    engine_registry.register(engine_registry.CustomEngine(
        name="mycuda", path=str(exe), backend="cuda"))

    def no_pin(backend, os_name):
        raise RuntimeError(f"no pinned engine build for {os_name}/{backend}")
    monkeypatch.setattr(runtime, "ensure_engine", no_pin)
    monkeypatch.setattr(runtime, "has_engine_asset", lambda b, o: False)
    gguf = GgufFile(repo="r", file="not-downloaded-yet.gguf", bytes=1, quant="Q4")
    got, record = server_ops.engine_binary_for(gguf, "cuda", "linux")
    assert got == exe and record["kind"] == "registered"
    assert record["name"] == "mycuda"


def test_a_pinned_backend_still_uses_the_pin(tmp_path, monkeypatch):
    from rigma import engine_registry, runtime, server_ops
    from rigma.models import GgufFile
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    engine_registry.register(engine_registry.CustomEngine(
        name="myvk", path=str(tmp_path / "x"), backend="vulkan"))
    pin = tmp_path / "pinned-llama-server"
    monkeypatch.setattr(runtime, "has_engine_asset", lambda b, o: True)
    monkeypatch.setattr(runtime, "ensure_engine", lambda b, o: pin)
    gguf = GgufFile(repo="r", file="m.gguf", bytes=1, quant="Q4")
    got, record = server_ops.engine_binary_for(gguf, "vulkan", "windows")
    assert got == pin and record["kind"] == "pinned"


def _windows_rocm(tmp_path, monkeypatch, register=True):
    """The packaged b13037 pin ships no windows/rocm build, so ROCm on Windows is
    served only by a build the owner registered."""
    from rigma import engine_registry, server_ops
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    monkeypatch.setattr(server_ops, "_os_name", lambda: "windows")
    exe = tmp_path / "hip" / "llama-server.exe"
    exe.parent.mkdir()
    exe.write_bytes(b"")
    if register:
        engine_registry.register(engine_registry.CustomEngine(
            name="myhip", path=str(exe), backend="rocm"))
    return exe


def test_a_plan_on_unpinned_rocm_reports_the_registered_builds_identity(
        tmp_path, monkeypatch):
    """A calibration taken on the owner's HIP build was compared against the
    pin's identity, so it read as stale on every check."""
    from types import SimpleNamespace
    from rigma import engine_build, server_ops
    from rigma.models import GgufFile
    exe = _windows_rocm(tmp_path, monkeypatch)
    monkeypatch.setattr(engine_build, "cached_build", lambda p: SimpleNamespace(
        ok=p == exe, identity="b10743+adfffbe" if p == exe else ""))
    gguf = GgufFile(repo="r", file="not-downloaded-yet.gguf", bytes=1, quant="Q4")
    assert server_ops.plan_engine_identity(gguf, "rocm") == "b10743+adfffbe"


def test_unpinned_rocm_is_offered_only_when_a_registered_build_serves_it(
        tmp_path, monkeypatch):
    """The pickers list `buildable` backends; reading that from the pin alone hid
    ROCm from an owner whose registered HIP build serves it."""
    from types import SimpleNamespace
    from rigma import engine_registry, probe, server_ops
    _windows_rocm(tmp_path, monkeypatch)
    monkeypatch.setattr(probe, "probe_hardware",
                        lambda gpus: _prof(["vulkan", "rocm"]))
    reg = SimpleNamespace(gpus=[])
    rows = {r["name"]: r for r in server_ops.available_backends(reg)}
    assert rows["rocm"] == {"name": "rocm", "buildable": True, "ready": True}
    assert rows["vulkan"]["buildable"] is True
    engine_registry.forget("myhip")
    rows = {r["name"]: r for r in server_ops.available_backends(reg)}
    assert rows["rocm"]["buildable"] is False
