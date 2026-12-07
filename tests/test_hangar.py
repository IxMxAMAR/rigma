"""Hangar: custom-model install, model listing, deletion, capability edits."""
import struct

import pytest

from rigma import hangar
from rigma.hangar import HangarError
from rigma.registry import Registry

T_U32, T_STR, T_ARR = 4, 8, 9


# --- AUDIT F07-1: a slug is not a path ---------------------------------------
def test_a_normal_slug_resolves_inside_custom_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    p = hangar.custom_spec_path("qwen3.6-35b-a3b")
    assert p.parent == hangar.custom_dir()
    assert p.name == "qwen3.6-35b-a3b.json"


def test_a_slug_cannot_escape_the_custom_models_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    for slug in ("..\\..\\outside", "../../outside", "..\\outside",
                 "a/b", "a\\b", "C:\\x", "con", "NUL", ".", "..", "", "x\x00y"):
        with pytest.raises(HangarError):
            hangar.custom_spec_path(slug)


def test_delete_model_refuses_a_traversing_slug(tmp_path, monkeypatch):
    # The delete path unlinks what _load_custom found. Before the fix a slug of
    # ..\..\outside read and unlinked <rigma_home>/outside.json.
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    with pytest.raises(HangarError):
        hangar.delete_model("..\\..\\outside")
    assert outside.is_file()


def test_a_spec_is_written_inside_custom_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    spec = hangar.ModelSpec(
        slug="a-model", family="test", kind="dense", n_layers=1,
        full_attn_layers=1, kv_heads=1, head_dim=1, native_ctx=2048, ggufs=[])
    hangar._write_spec(spec)
    assert (hangar.custom_dir() / "a-model.json").is_file()
    assert hangar._load_custom("a-model") is not None
    assert hangar._load_custom("no-such-model") is None


def _s(b):
    return struct.pack("<Q", len(b)) + b


def _kv_u32(k, v):
    return _s(k) + struct.pack("<I", T_U32) + struct.pack("<I", v)


def _kv_str(k, v):
    return _s(k) + struct.pack("<I", T_STR) + _s(v)


def _gguf_bytes(kvs):
    return (b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0)
            + struct.pack("<Q", len(kvs)) + b"".join(kvs))


def _dense_gguf(tmp_path, name=b"Spicy Tune 8B", fname="SpicyTune-Q4_K_M.gguf"):
    p = tmp_path / fname
    p.write_bytes(_gguf_bytes([
        _kv_str(b"general.architecture", b"qwen3"),
        _kv_str(b"general.name", name),
        _kv_u32(b"qwen3.block_count", 8),
        _kv_u32(b"qwen3.context_length", 32768),
        _kv_u32(b"qwen3.embedding_length", 1024),
        _kv_u32(b"qwen3.attention.head_count", 16),
        _kv_u32(b"qwen3.attention.head_count_kv", 2),
        _kv_str(b"tokenizer.chat_template", b"{% if tools %}x{% endif %}"),
    ]) + b"\x00" * 512)
    return p


def _mmproj_gguf(tmp_path, fname="mmproj-spicy.gguf"):
    p = tmp_path / fname
    p.write_bytes(_gguf_bytes([
        _kv_str(b"general.architecture", b"clip"),
        _kv_u32(b"clip.vision.image_size", 768),
    ]))
    return p


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def test_install_moves_file_writes_spec_and_registry_sees_it(home, tmp_path):
    src = _dense_gguf(tmp_path)
    spec = hangar.install_model(src)
    assert spec.slug == "spicy-tune-8b"
    assert not src.exists()                                  # moved, not copied
    assert (home / "models" / "SpicyTune-Q4_K_M.gguf").exists()
    assert spec.ggufs[0].quant == "Q4_K_M"                  # from filename
    assert spec.capabilities == ["tools"]
    reg = Registry.load()
    assert reg.models["spicy-tune-8b"].custom is True
    assert reg.models["spicy-tune-8b"].native_ctx == 32768


def test_install_rejects_non_gguf_and_missing(home, tmp_path):
    with pytest.raises(HangarError, match="no such file"):
        hangar.install_model(tmp_path / "ghost.gguf")
    bad = tmp_path / "notes.txt"
    bad.write_text("hi")
    with pytest.raises(HangarError, match=".gguf"):
        hangar.install_model(bad)
    junk = tmp_path / "junk.gguf"
    junk.write_bytes(b"NOPE" + b"\x00" * 32)
    with pytest.raises(HangarError, match="not a GGUF"):
        hangar.install_model(junk)
    assert junk.exists()                     # failed install never eats a file


def test_install_rejects_slug_collision_with_registry(home, tmp_path):
    src = _dense_gguf(tmp_path, name=b"qwen3.6 35b a3b")
    with pytest.raises(HangarError, match="already exists"):
        hangar.install_model(src)
    assert src.exists()


def test_mmproj_requires_attach_and_grants_vision(home, tmp_path):
    mm = _mmproj_gguf(tmp_path)
    with pytest.raises(HangarError, match="mmproj"):
        hangar.install_model(mm)
    hangar.install_model(_dense_gguf(tmp_path))
    spec = hangar.install_model(mm, attach_to="spicy-tune-8b")
    assert spec.mmproj is not None and "vision" in spec.capabilities
    assert (home / "models" / "mmproj-spicy.gguf").exists()
    with pytest.raises(HangarError, match="not a custom model"):
        hangar.install_model(_mmproj_gguf(tmp_path, "mm2.gguf"),
                             attach_to="qwen3.6-35b-a3b")


def test_list_models_reports_disk_and_running(home, tmp_path):
    hangar.install_model(_dense_gguf(tmp_path))
    from rigma import state as st
    import os
    st.write_state("spicy-tune-8b", "Q4_K_M", 11500,
                   engine_pid=os.getpid(), ui_pid=os.getpid())
    out = hangar.list_models()
    by_slug = {m["slug"]: m for m in out["models"]}
    me = by_slug["spicy-tune-8b"]
    assert me["custom"] and me["running"]
    assert me["quants"][0]["on_disk"] is True
    assert by_slug["qwen3.6-35b-a3b"]["running"] is False
    assert out["disk"]["free_gb"] > 0


def test_delete_refuses_running_file_then_deletes_when_stopped(home, tmp_path):
    hangar.install_model(_dense_gguf(tmp_path))
    from rigma import state as st
    import os
    st.write_state("spicy-tune-8b", "Q4_K_M", 11500,
                   engine_pid=os.getpid(), ui_pid=os.getpid())
    with pytest.raises(HangarError, match="running"):
        hangar.delete_file("spicy-tune-8b", "SpicyTune-Q4_K_M.gguf")
    st.clear_state()
    hangar.delete_file("spicy-tune-8b", "SpicyTune-Q4_K_M.gguf")
    assert not (home / "models" / "SpicyTune-Q4_K_M.gguf").exists()


def test_delete_model_removes_spec_and_files_custom_only(home, tmp_path):
    hangar.install_model(_dense_gguf(tmp_path))
    hangar.install_model(_mmproj_gguf(tmp_path), attach_to="spicy-tune-8b")
    hangar.delete_model("spicy-tune-8b")
    assert "spicy-tune-8b" not in Registry.load().models
    assert not (home / "models" / "SpicyTune-Q4_K_M.gguf").exists()
    assert not (home / "models" / "mmproj-spicy.gguf").exists()
    with pytest.raises(HangarError, match="custom"):
        hangar.delete_model("qwen3.6-35b-a3b")


def test_patch_capabilities_custom_only_vision_needs_mmproj(home, tmp_path):
    hangar.install_model(_dense_gguf(tmp_path))
    spec = hangar.patch_capabilities("spicy-tune-8b", ["tools", "thinking"])
    assert spec.capabilities == ["thinking", "tools"]
    with pytest.raises(HangarError, match="mmproj"):
        hangar.patch_capabilities("spicy-tune-8b", ["vision"])
    with pytest.raises(HangarError, match="custom"):
        hangar.patch_capabilities("qwen3.6-35b-a3b", ["tools"])
    with pytest.raises(HangarError, match="unknown"):
        hangar.patch_capabilities("spicy-tune-8b", ["telepathy"])


def test_registry_wins_slug_collision_on_load(home, tmp_path):
    hangar.custom_dir().mkdir(parents=True, exist_ok=True)
    (hangar.custom_dir() / "evil.json").write_text(
        '{"slug": "qwen3.6-35b-a3b", "family": "x", "kind": "dense",'
        '"n_layers": 1, "full_attn_layers": 1, "kv_heads": 1, "head_dim": 1,'
        '"native_ctx": 2048, "ggufs": [], "custom": true}', encoding="utf-8")
    reg = Registry.load()
    assert reg.models["qwen3.6-35b-a3b"].custom is False    # bundled spec wins


def test_install_refuses_filename_collision_on_disk(home, tmp_path):
    """Review 2026-07-17 CRITICAL: same filename, different general.name —
    the move must never clobber a file another model already owns."""
    hangar.install_model(_dense_gguf(tmp_path))
    src2 = _dense_gguf(tmp_path, name=b"Totally Different Model")
    with pytest.raises(HangarError, match="already exists in Rigma"):
        hangar.install_model(src2)
    assert src2.exists()                        # source untouched
    spec = hangar._load_custom("spicy-tune-8b")
    assert spec is not None                     # original spec intact


def test_ensure_model_short_circuits_disk_and_never_fetches_local(home,
                                                                  tmp_path):
    """Review 2026-07-17 CRITICAL: repo='local' must never reach HF, and any
    on-disk file returns without a network call."""
    import rigma.runtime as runtime
    from rigma.models import GgufFile

    def _boom(**kw):
        raise AssertionError("hf_hub_download must not be called")
    orig = runtime.hf_hub_download
    runtime.hf_hub_download = _boom
    try:
        f = hangar.models_dir() / "onDisk.gguf"
        f.write_bytes(b"x")
        got = runtime.ensure_model(GgufFile(repo="unsloth/whatever",
                                            file="onDisk.gguf", bytes=1,
                                            quant="Q4"))
        assert got == f
        got = runtime.ensure_model(GgufFile(repo="local", file="onDisk.gguf",
                                            bytes=1, quant="LOCAL"))
        assert got == f
        with pytest.raises(RuntimeError, match="local-only"):
            runtime.ensure_model(GgufFile(repo="local", file="gone.gguf",
                                          bytes=1, quant="LOCAL"))
    finally:
        runtime.hf_hub_download = orig


def test_list_models_marks_pullable(home, tmp_path):
    """User-reported 2026-07-18: no download option for added/registry models.
    Registry + HF-added models have a real repo (pullable); drag-dropped ones
    are repo='local' (not)."""
    hangar.install_model(_dense_gguf(tmp_path))     # drag-drop -> repo 'local'
    out = hangar.list_models()
    by = {m["slug"]: m for m in out["models"]}
    # a bundled registry model's quants are downloadable
    reg_q = by["qwen3.6-35b-a3b"]["quants"][0]
    assert reg_q["pullable"] is True and reg_q["on_disk"] is False
    # the drag-dropped custom's quant is local-only (not re-downloadable)
    assert by["spicy-tune-8b"]["quants"][0]["pullable"] is False


def test_list_models_mmproj_pullable(home, tmp_path):
    """User-reported 2026-07-18: downloaded the model but no way to get its
    vision projector. mmproj of an HF-added model must be downloadable."""
    from rigma.models import GgufFile
    hangar.install_model(_dense_gguf(tmp_path))
    # simulate an HF-added model with a real-repo mmproj (not local)
    spec = hangar._load_custom("spicy-tune-8b")
    spec = spec.model_copy(update={
        "mmproj": GgufFile(repo="some/hf-repo", file="mmproj-x.gguf",
                           bytes=900 * 2**20, quant="F16"),
        "capabilities": sorted(set(spec.capabilities) | {"vision"})})
    hangar._write_spec(spec)
    out = hangar.list_models()
    mm = {m["slug"]: m for m in out["models"]}["spicy-tune-8b"]["mmproj"]
    assert mm is not None and mm["on_disk"] is False
    assert mm["pullable"] is True     # real repo -> a Download button appears


def test_download_file_streams_with_progress_and_resume(home, tmp_path,
                                                        monkeypatch):
    """User-reported 2026-07-18: download progress stuck at 'connecting…'
    because hf's partials are hashed. The direct downloader reports exact
    bytes and resumes from a .part file."""
    import httpx
    from rigma import hangar

    class _Resp:
        def __init__(self, code, chunks, hdrs=None):
            self.status_code = code
            self._chunks = chunks
            self.headers = hdrs or {}
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def iter_bytes(self, n):
            yield from self._chunks

    # fresh download: 200 with 3 x 1MB chunks. The origin declares its length,
    # as a real one does — without it the transfer is unverifiable and
    # _install_download refuses it (AUDIT 06R3-2).
    seen = []
    total = 3 * 2**20
    monkeypatch.setattr(hangar.httpx if hasattr(hangar, "httpx") else httpx,
                        "stream",
                        lambda *a, **k: _Resp(200, [b"x" * 2**20] * 3,
                                              {"content-length": str(total)}))
    import rigma.hangar as H
    monkeypatch.setattr("httpx.stream",
                        lambda *a, **k: _Resp(200, [b"x" * 2**20] * 3,
                                              {"content-length": str(total)}))
    dest = tmp_path / "m.gguf"
    n = H._download_file("r/x", "m.gguf", dest, lambda b: seen.append(b))
    assert n == 3 * 2**20 and dest.exists() and dest.stat().st_size == n
    assert seen and seen[-1] == n and seen == sorted(seen)   # monot, exact
    assert not (tmp_path / "m.gguf.part").exists()           # renamed cleanly

    # resume: a .part already has 1MB, server returns 206 with the remaining 2MB
    dest2 = tmp_path / "r.gguf"
    (tmp_path / "r.gguf.part").write_bytes(b"y" * 2**20)
    # A partial is only a resume point for the (repo, file) that wrote it —
    # otherwise it is another model's bytes under a shared basename, and gets
    # discarded instead of appended to (F27, tests/test_audit_hangar.py).
    H._claim_partial(dest2, "r/x", "r.gguf")
    ranged = {}
    def _stream(method, url, headers=None, **k):
        ranged["range"] = (headers or {}).get("range")
        # on a 206 content-length is the SLICE and only content-range carries
        # the whole object — which is what the final size check compares to.
        return _Resp(206, [b"z" * 2**20] * 2,
                     {"content-length": str(2 * 2**20),
                      "content-range": f"bytes {2**20}-{total - 1}/{total}"})
    monkeypatch.setattr("httpx.stream", _stream)
    n2 = H._download_file("r/x", "r.gguf", dest2, lambda b: None)
    assert ranged["range"] == "bytes=1048576-"        # asked to resume
    assert n2 == 3 * 2**20 and dest2.stat().st_size == n2   # 1 + 2 MB


def test_pull_progress_reads_live_bytes(home):
    from rigma import hangar
    hangar._PULLS["slugX::big.gguf"] = {"status": "downloading",
                                        "total": 100, "done": 42}
    try:
        assert hangar.pull_progress("big.gguf", 100) == 42
        assert hangar.pull_progress("other.gguf", 100) == 0
    finally:
        hangar._PULLS.pop("slugX::big.gguf", None)


# --- healing a spec written by an older probe ---------------------------------
def _hybrid_gguf(path, *, nextn: bool = True, template: bool = True):
    """Qwen3.5/3.8 shape: scalar kv head count + full_attention_interval, and a
    tensor table that may or may not carry the MTP projections."""
    def tensor(name, dims):
        return (_s(name) + struct.pack("<I", len(dims))
                + b"".join(struct.pack("<Q", d) for d in dims)
                + struct.pack("<I", 0) + struct.pack("<Q", 0))
    kvs = [
        _kv_str(b"general.architecture", b"qwen35"),
        _kv_str(b"general.name", b"Hybrid Tune"),
        _kv_u32(b"qwen35.block_count", 9),          # 8 real + 1 MTP block
        _kv_u32(b"qwen35.context_length", 262144),
        _kv_u32(b"qwen35.embedding_length", 512),
        _kv_u32(b"qwen35.attention.head_count", 8),
        _kv_u32(b"qwen35.attention.head_count_kv", 2),
        _kv_u32(b"qwen35.attention.key_length", 64),
        _kv_u32(b"qwen35.full_attention_interval", 4),
        _kv_u32(b"qwen35.nextn_predict_layers", 1),
    ]
    if template:
        kvs.append(_kv_str(b"tokenizer.chat_template", b"{% if tools %}x{% endif %}"))
    tensors = [tensor(b"blk.0.attn_q.weight", [8, 8])]
    if nextn:
        tensors.append(tensor(b"blk.8.nextn.eh_proj.weight", [8, 8]))
    path.write_bytes(b"GGUF" + struct.pack("<I", 3)
                     + struct.pack("<Q", len(tensors))
                     + struct.pack("<Q", len(kvs))
                     + b"".join(kvs) + b"".join(tensors))
    return path


def _stale_spec(home, fname, **over):
    """A spec as an older probe would have written it: every layer counted as
    full attention, the MTP block counted as a decoder layer, no probe_version."""
    import json
    d = home / "custom" / "models"
    d.mkdir(parents=True, exist_ok=True)
    spec = {"slug": "hybrid-tune", "family": "qwen35", "kind": "dense",
            "n_layers": 9, "full_attn_layers": 9, "kv_heads": 2,
            "head_dim": 64, "native_ctx": 262144,
            "ggufs": [{"repo": "local", "file": fname, "bytes": 4096,
                       "quant": "Q4_K_M"}],
            "capabilities": ["vision"], "custom": True}
    spec.update(over)
    (d / "hybrid-tune.json").write_text(json.dumps(spec), encoding="utf-8")
    return spec


def test_heal_reprobes_a_spec_written_before_the_probe_improved(home, tmp_path):
    """Quant labels already healed on read; geometry did not, so a model added
    before a fix kept the wrong numbers forever and the only cure was to delete
    and re-add it. The APEX 35B on the owner's machine was stored as 41-of-41
    full-attention layers when the file says 10-of-40 — a 4x overstatement of
    its KV cache that had been capping its context since the day it was added."""
    (home / "models").mkdir(parents=True, exist_ok=True)
    _hybrid_gguf(home / "models" / "h.gguf")
    _stale_spec(home, "h.gguf")
    spec = Registry.load().models["hybrid-tune"]
    assert spec.full_attn_layers == 2      # 8 real layers // interval 4
    assert spec.n_layers == 8              # the MTP block is not a decoder layer
    assert spec.mtp_layers == 1
    assert spec.probe_version == hangar.PROBE_VERSION
    assert "tools" in spec.capabilities    # newly detected...
    assert "vision" in spec.capabilities   # ...without dropping a hand-set one


def test_heal_persists_so_the_next_load_is_free(home, tmp_path):
    import json
    (home / "models").mkdir(parents=True, exist_ok=True)
    _hybrid_gguf(home / "models" / "h.gguf")
    _stale_spec(home, "h.gguf")
    Registry.load()
    on_disk = json.loads(
        (home / "custom" / "models" / "hybrid-tune.json").read_text())
    assert on_disk["full_attn_layers"] == 2
    assert on_disk["probe_version"] == hangar.PROBE_VERSION


def test_heal_cannot_run_without_the_file_and_says_nothing_false(home):
    """Nothing downloaded yet: leave the spec alone rather than invent a
    correction. It heals on the next load after a pull."""
    _stale_spec(home, "not-downloaded.gguf")
    spec = Registry.load().models["hybrid-tune"]
    assert spec.full_attn_layers == 9       # untouched
    assert spec.probe_version == 0          # still owed a re-probe


def test_heal_drops_an_mtp_capability_the_file_disproves(home):
    (home / "models").mkdir(parents=True, exist_ok=True)
    _hybrid_gguf(home / "models" / "h.gguf", nextn=False)
    _stale_spec(home, "h.gguf", capabilities=["mtp", "vision"])
    spec = Registry.load().models["hybrid-tune"]
    assert "mtp" not in spec.capabilities   # header claimed it, tensors deny it
    assert "vision" in spec.capabilities
    assert spec.ggufs[0].mtp is False


def test_heal_records_mtp_per_file(home):
    (home / "models").mkdir(parents=True, exist_ok=True)
    _hybrid_gguf(home / "models" / "h.gguf", nextn=True)
    _stale_spec(home, "h.gguf")
    spec = Registry.load().models["hybrid-tune"]
    assert spec.ggufs[0].mtp is True
    assert "mtp" in spec.capabilities


def _mamba_gguf(path):
    """A pure-Mamba header: a complete ssm.* geometry and NO attention keys."""
    kvs = [
        _kv_str(b"general.architecture", b"mamba"),
        _kv_str(b"general.name", b"Mamba Tune"),
        _kv_u32(b"mamba.block_count", 48),
        _kv_u32(b"mamba.context_length", 32768),
        _kv_u32(b"mamba.embedding_length", 2048),
        _kv_u32(b"mamba.ssm.state_size", 128),
        _kv_u32(b"mamba.ssm.inner_size", 4096),
        _kv_u32(b"mamba.ssm.conv_kernel", 4),
        _kv_u32(b"mamba.ssm.group_count", 1),
    ]
    path.write_bytes(b"GGUF" + struct.pack("<I", 3)
                     + struct.pack("<Q", 0) + struct.pack("<Q", len(kvs))
                     + b"".join(kvs))
    return path


def test_heal_carries_an_unknown_recurrent_geometry(home):
    """A2d: a pure-Mamba spec stored by the old probe has kv_heads = 0, which the
    heal gate used to reject — so its silent zero would have survived the fix and
    the model would still have been read as dense. PROBE_VERSION 5 re-probes it,
    the gate accepts the positive answer about recurrence, and the flag reaches
    the spec."""
    from rigma.resolve import recurrent_state_unknown
    (home / "models").mkdir(parents=True, exist_ok=True)
    _mamba_gguf(home / "models" / "m.gguf")
    _stale_spec(home, "m.gguf")
    spec = Registry.load().models["hybrid-tune"]
    assert spec.probe_version == hangar.PROBE_VERSION
    assert spec.rs_geometry_unknown is True
    assert recurrent_state_unknown(spec)


def _nokv_gguf(path):
    """A dense header that declares attention heads but NO
    `attention.head_count_kv`: the probe derives kv_heads = 0 and reports the KV
    geometry unknown (A2d-kv)."""
    kvs = [
        _kv_str(b"general.architecture", b"qwen3"),
        _kv_str(b"general.name", b"No-KV Tune"),
        _kv_u32(b"qwen3.block_count", 8),
        _kv_u32(b"qwen3.context_length", 32768),
        _kv_u32(b"qwen3.embedding_length", 1024),
        _kv_u32(b"qwen3.attention.head_count", 16),
    ]
    path.write_bytes(b"GGUF" + struct.pack("<I", 3)
                     + struct.pack("<Q", 0) + struct.pack("<Q", len(kvs))
                     + b"".join(kvs))
    return path


def test_heal_carries_an_unknown_kv_geometry(home):
    """A2d-kv: a spec for a header that omitted `attention.head_count_kv` has
    kv_heads = 0 and no rs flag, so the OLD heal gate rejected it — its confident
    `kv=0MB` would have survived the fix. PROBE_VERSION 6 re-probes it, the new
    `kv_geometry_unknown` branch of the gate accepts it, and the flag reaches the
    spec and the persisted store."""
    import json

    from rigma.resolve import kv_geometry_unknown
    (home / "models").mkdir(parents=True, exist_ok=True)
    _nokv_gguf(home / "models" / "n.gguf")
    _stale_spec(home, "n.gguf", n_layers=8, full_attn_layers=8,
                kv_heads=0, head_dim=64)
    spec = Registry.load().models["hybrid-tune"]
    assert spec.probe_version == hangar.PROBE_VERSION
    assert spec.kv_heads == 0
    assert spec.kv_geometry_unknown is True
    assert kv_geometry_unknown(spec)
    on_disk = json.loads(
        (home / "custom" / "models" / "hybrid-tune.json").read_text())
    assert on_disk["kv_geometry_unknown"] is True
    assert on_disk["probe_version"] == hangar.PROBE_VERSION


def test_registry_models_are_never_rewritten_by_healing(home, tmp_path):
    """Registry entries are hand-authored and researched. Healing only ever
    touches custom imports."""
    from rigma.models import GgufFile, ModelSpec
    spec = ModelSpec(slug="curated", family="qwen3.6", kind="moe", n_layers=40,
                     full_attn_layers=10, kv_heads=2, head_dim=256,
                     native_ctx=262144, custom=False,
                     ggufs=[GgufFile(repo="r", file="x.gguf", bytes=1,
                                     quant="Q4_K_M")])
    assert hangar.heal_spec(spec) is spec


def test_missing_chat_template_is_surfaced_not_shown_as_no_capabilities(home,
                                                                       tmp_path):
    """jaromer's Qwen3.8-27B ships no tokenizer.chat_template, so it listed no
    capabilities at all next to unsloth's build of the same base model listing
    four. An empty list was the absence of evidence, presented as a finding."""
    (home / "models").mkdir(parents=True, exist_ok=True)
    _hybrid_gguf(home / "models" / "h.gguf", template=False)
    _stale_spec(home, "h.gguf", capabilities=[])
    listed = hangar.list_models(Registry.load())["models"]
    row = next(m for m in listed if m["slug"] == "hybrid-tune")
    assert row["has_template"] is False
    assert row["capabilities"] == ["mtp"]   # from tensors, not from a template


# --- a gguf that does not say what it is --------------------------------------
def test_generic_gguf_names_fall_back_to_what_the_user_pointed_at():
    """A model is keyed by the `general.name` inside its gguf, which is what
    makes two mirrors of one model dedupe. Some quantisers never set it: the
    Apriel 1.6 decensored build calls itself "base-model", so it sat in the
    library under that name with nothing tying it to the repo. Worse, the name
    is not unique — the next model that self-describes the same way is refused
    as a duplicate of something unrelated."""
    assert hangar.model_slug("base-model", "Apriel-1.6-15b-Thinker-GGUF") == \
        "apriel-1.6-15b-thinker-gguf"
    assert hangar.model_slug("model", "Spicy-Tune-8B") == "spicy-tune-8b"
    assert hangar.model_slug("", "Fallback-Repo") == "fallback-repo"


def test_a_real_gguf_name_is_still_preferred_over_the_repo():
    # the dedupe property must survive: two mirrors of one model share its name
    assert hangar.model_slug("Qwen3.8 27B", "some-mirror-repo") == "qwen3.8-27b"


# --- renaming carries everything else keyed by the slug -----------------------
def test_rename_carries_the_repaired_template(home, tmp_path):
    """A slug is not just a label: the repaired chat template lives at
    templates/<slug>.jinja. Renaming by hand orphaned it, so a model that had
    been given a working template came back on its broken embedded one."""
    (home / "models").mkdir(parents=True, exist_ok=True)
    _hybrid_gguf(home / "models" / "h.gguf")
    _stale_spec(home, "h.gguf")
    (home / "templates").mkdir(parents=True, exist_ok=True)
    (home / "templates" / "hybrid-tune.jinja").write_text("TEMPLATE", encoding="utf-8")
    hangar.rename_model("hybrid-tune", "something-meaningful")
    assert not (home / "templates" / "hybrid-tune.jinja").exists()
    assert (home / "templates" / "something-meaningful.jinja").read_text(
        encoding="utf-8") == "TEMPLATE"
    assert "something-meaningful" in Registry.load().models
    assert "hybrid-tune" not in Registry.load().models


def test_rename_carries_the_calibration_rows(home):
    """Calibration is keyed "<slug>:<quant>:<backend>". A rename that dropped
    them silently un-tuned a model that had been measured."""
    import json
    (home / "models").mkdir(parents=True, exist_ok=True)
    _hybrid_gguf(home / "models" / "h.gguf")
    _stale_spec(home, "h.gguf")
    (home / "calibration.json").write_text(json.dumps({
        "hybrid-tune:Q4_K_M:vulkan": {"flags": {"flash_attn": "off"}},
        "other-model:Q4_K_M:vulkan": {"flags": {}},
    }), encoding="utf-8")
    hangar.rename_model("hybrid-tune", "renamed")
    rows = json.loads((home / "calibration.json").read_text(encoding="utf-8"))
    assert "renamed:Q4_K_M:vulkan" in rows
    assert "hybrid-tune:Q4_K_M:vulkan" not in rows
    assert "other-model:Q4_K_M:vulkan" in rows      # untouched


def test_rename_refuses_to_collide(home):
    (home / "models").mkdir(parents=True, exist_ok=True)
    _hybrid_gguf(home / "models" / "h.gguf")
    _stale_spec(home, "h.gguf")
    existing = next(iter(Registry.load().models))
    with pytest.raises(HangarError, match="already exists"):
        hangar.rename_model("hybrid-tune", existing)


def test_rename_refuses_while_the_model_is_running(home, monkeypatch):
    (home / "models").mkdir(parents=True, exist_ok=True)
    _hybrid_gguf(home / "models" / "h.gguf")
    _stale_spec(home, "h.gguf")
    from rigma import state as st
    monkeypatch.setattr(st, "read_state", lambda: {"model": "hybrid-tune"})
    with pytest.raises(HangarError, match="running"):
        hangar.rename_model("hybrid-tune", "renamed")


# --- explicit re-probe reaches what the automatic heal cannot -----------------
def test_reprobe_offline_says_so_when_nothing_is_downloaded(home):
    """heal_spec is local-file-only on purpose (it runs on every registry
    load). --offline keeps that contract and reports honestly instead of
    silently doing nothing."""
    _stale_spec(home, "never-downloaded.gguf")
    with pytest.raises(HangarError, match="downloaded"):
        hangar.reprobe("hybrid-tune", allow_remote=False)


def test_reprobe_prefers_the_local_file_over_the_network(home, monkeypatch):
    (home / "models").mkdir(parents=True, exist_ok=True)
    _hybrid_gguf(home / "models" / "h.gguf")
    _stale_spec(home, "h.gguf")

    def _boom(*a, **k):
        raise AssertionError("reprobe hit the network with the file on disk")
    monkeypatch.setattr("rigma.hf_browse.remote_inspect", _boom)
    spec = hangar.reprobe("hybrid-tune")
    assert spec.full_attn_layers == 2 and spec.n_layers == 8


def test_reprobe_refuses_registry_models(home):
    with pytest.raises(HangarError, match="hand-authored"):
        hangar.reprobe("definitely-not-a-custom-model")


# --- every model gets repetition control, even one nothing curated matches ---
# Live 2026-08-18: a dense 27B added from Hugging Face wrote 81,544 characters
# in ONE write_file call - the same ~280-character stanza about 200 times. Its
# spec carried default_params = {}, so llama-server's bare defaults applied:
# repeat_penalty 1.0 (off) and dry_multiplier 0.0 (off). Worse, repeat_last_n
# defaults to 64 tokens while the repeating cycle was ~70 tokens, so a
# token-level penalty could not have seen it even switched on. DRY matches
# repeated SEQUENCES over a long window and is the mechanism that works.
# Every curated registry model already sets dry_multiplier 0.8; only imports
# that matched no curated geometry fell through to nothing.

def test_an_import_with_no_curated_sibling_still_gets_dry(home, tmp_path):
    from rigma.models import GgufFile, ModelSpec
    spec = ModelSpec(slug="orphan", family="nothing-like-it", kind="dense",
                     n_layers=97, full_attn_layers=97, kv_heads=7,
                     head_dim=111, native_ctx=8192, custom=True,
                     ggufs=[GgufFile(repo="r", file="o.gguf", bytes=1,
                                     quant="Q4_K_M")])
    out = hangar.inherit_family_defaults(spec)
    assert out.default_params.get("dry_multiplier"), \
        "a model with no sampling defaults runs with no repetition control"


def test_a_model_that_already_has_defaults_is_left_alone():
    from rigma.models import GgufFile, ModelSpec
    mine = {"temperature": 0.75, "dry_multiplier": 0.5}
    spec = ModelSpec(slug="opinionated", family="x", kind="dense", n_layers=97,
                     full_attn_layers=97, kv_heads=7, head_dim=111,
                     native_ctx=8192, custom=True, default_params=dict(mine),
                     ggufs=[GgufFile(repo="r", file="o.gguf", bytes=1,
                                     quant="Q4_K_M")])
    assert hangar.inherit_family_defaults(spec).default_params == mine


def test_qwen4_does_not_inherit_qwen36_sampling_through_shared_geometry():
    """Qwen4-35B-A3B has Qwen3.6-35B-A3B's exact layer geometry and a 4x
    window. It must get its own declared sampling, not 3.6's non-thinking
    preset (0.7 / 0.8 / 20)."""
    from rigma.models import GgufFile, ModelSpec
    spec = ModelSpec(slug="qwen4-35b-a3b", family="qwen4exp", kind="moe",
                     n_layers=40, full_attn_layers=10, kv_heads=2, head_dim=256,
                     native_ctx=1048576, custom=True,
                     ggufs=[GgufFile(repo="r", file="q4.gguf", bytes=1,
                                     quant="Q4_K_M")])
    probe = {"sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}}
    out = hangar.inherit_family_defaults(spec, probe).default_params
    assert out.get("temperature") == 1.0 and out.get("top_p") == 0.95, out


def test_a_qwen36_fine_tune_still_inherits_its_card():
    from rigma.models import GgufFile, ModelSpec
    spec = ModelSpec(slug="q36-ft", family="qwen35moe", kind="moe", n_layers=40,
                     full_attn_layers=10, kv_heads=2, head_dim=256,
                     native_ctx=262144, custom=True,
                     ggufs=[GgufFile(repo="r", file="f.gguf", bytes=1,
                                     quant="Q4_K_M")])
    assert hangar.inherit_family_defaults(spec).default_params.get(
        "temperature") == 0.7


def test_a_qwen3_vl_fine_tune_inherits_despite_the_registrys_short_window():
    """The registry lists qwen3-vl-8b at 32,768 while its GGUFs declare 262,144,
    so telling generations apart by the window refused a real sibling."""
    from rigma.models import GgufFile, ModelSpec
    spec = ModelSpec(slug="vl-ft", family="qwen3vl", kind="dense", n_layers=36,
                     full_attn_layers=36, kv_heads=8, head_dim=128,
                     native_ctx=262144, custom=True,
                     ggufs=[GgufFile(repo="r", file="f.gguf", bytes=1,
                                     quant="Q4_K_M")])
    assert hangar.inherit_family_defaults(spec).default_params.get(
        "temperature") == 0.7


def test_healing_repairs_a_stored_spec_that_has_no_defaults(home):
    """The two models already in the owner's library were added before this
    and carry {}. The repair must not need the multi-GB gguf on disk — one of
    them has no quant downloaded at all."""
    _stale_spec(home, "never-downloaded.gguf", probe_version=hangar.PROBE_VERSION)
    spec = Registry.load().models["hybrid-tune"]
    assert spec.default_params.get("dry_multiplier"), \
        "healing must fix sampling defaults without a file to probe"


def test_dry_baseline_covers_more_than_the_repeat_window(home):
    """The failure was a ~70-token cycle against a 64-token repeat window.
    Whatever baseline we ship must look back further than that."""
    from rigma.models import GgufFile, ModelSpec
    spec = ModelSpec(slug="orphan2", family="x", kind="dense", n_layers=97,
                     full_attn_layers=97, kv_heads=7, head_dim=111,
                     native_ctx=8192, custom=True,
                     ggufs=[GgufFile(repo="r", file="o.gguf", bytes=1,
                                     quant="Q4_K_M")])
    p = hangar.inherit_family_defaults(spec).default_params
    assert p.get("dry_penalty_last_n", 0) >= 1024


# --- a repaired chat template is part of the model's story --------------------
# The Models page warns "no chat template in this gguf ... running on the
# engine's fallback format". True when the gguf ships none AND nothing replaces
# it — but Rigma already supports dropping a repaired template at
# templates/<slug>.jinja, and both cli.up and server_ops.switch_model pass it to
# llama-server with --chat-template-file. The page did not look there, so after
# a template was installed for the owner's model the warning kept saying the
# model ran on a fallback it no longer used (live 2026-08-19).

def test_a_model_reports_its_installed_template_override(home, tmp_path):
    (home / "models").mkdir(parents=True, exist_ok=True)
    _hybrid_gguf(home / "models" / "h.gguf", template=False)
    _stale_spec(home, "h.gguf", capabilities=[])
    listed = hangar.list_models(Registry.load())["models"]
    row = next(m for m in listed if m["slug"] == "hybrid-tune")
    assert row["has_template"] is False
    assert row["template_override"] is False       # nothing installed yet

    (home / "templates").mkdir(parents=True, exist_ok=True)
    (home / "templates" / "hybrid-tune.jinja").write_text(
        "{{ messages }}", encoding="utf-8")
    listed = hangar.list_models(Registry.load())["models"]
    row = next(m for m in listed if m["slug"] == "hybrid-tune")
    assert row["template_override"] is True, \
        "the page must know a repaired template is in use"


def test_a_model_whose_gguf_has_a_template_says_so_either_way(home):
    (home / "models").mkdir(parents=True, exist_ok=True)
    _hybrid_gguf(home / "models" / "h.gguf", template=True)
    _stale_spec(home, "h.gguf")
    row = next(m for m in hangar.list_models(Registry.load())["models"]
               if m["slug"] == "hybrid-tune")
    assert row["has_template"] is True
    assert row["template_override"] is False


# --- DRY must not eat filenames ----------------------------------------------
# Live 2026-08-19, and my own regression. The DRY baseline added earlier that
# day used dry_allowed_length 2, which penalises ANY repeated run longer than
# two tokens. A filename is 8-12 tokens, so once Chapter_02_Shubhashini.txt was
# in context, re-typing it was punished and the model emitted a MUTATION
# instead: Shubhash -> Shabhash -> Shaubha, and .txt -> .ttf. Tool calling fell
# apart, and the owner reasonably asked whether something had been downgraded.
#
# The loop DRY was added to stop was a ~70-token stanza repeated ~200 times.
# A far larger allowed_length still catches that by a wide margin while leaving
# filenames, paths, character names and quoted lines alone. The project already
# knew the adjacent lesson: RUN_PARAMS pairs DRY with temperature 0.3 because
# "the call syntax must be boring" — but a writing chat cannot use temp 0.3, so
# the allowed_length is the lever that has to carry it.

def test_the_dry_baseline_does_not_penalise_a_filename_sized_repeat():
    from rigma.hangar import params_from_probe
    p = params_from_probe()
    assert p["dry_multiplier"] > 0, "repetition protection must still exist"
    assert p["dry_allowed_length"] >= 12, (
        "a repeated filename is ~8-12 tokens; penalising it makes the model "
        "invent variants instead of re-typing the name")


def test_the_dry_baseline_still_catches_a_stanza_loop():
    """The failure it exists for was a ~70-token block repeated ~200 times."""
    from rigma.hangar import params_from_probe
    p = params_from_probe()
    assert p["dry_allowed_length"] < 70
    assert p["dry_penalty_last_n"] >= 1024


def test_a_quant_row_says_whether_it_is_the_one_running(home, monkeypatch):
    """The card showed RUNNING but not WHICH quant, and with two on disk there
    was no way to tell them apart (owner, 2026-08-19)."""
    (home / "models").mkdir(parents=True, exist_ok=True)
    _hybrid_gguf(home / "models" / "h-Q4_K_M.gguf")
    _stale_spec(home, "h-Q4_K_M.gguf")
    from rigma import state as st
    monkeypatch.setattr(st, "read_state",
                        lambda: {"model": "hybrid-tune", "quant": "Q4_K_M"})
    row = next(m for m in hangar.list_models(Registry.load())["models"]
               if m["slug"] == "hybrid-tune")
    on = [q for q in row["quants"] if q["running"]]
    assert len(on) == 1 and on[0]["quant"] == "Q4_K_M"
    monkeypatch.setattr(st, "read_state", lambda: {"model": "other"})
    row = next(m for m in hangar.list_models(Registry.load())["models"]
               if m["slug"] == "hybrid-tune")
    assert not any(q["running"] for q in row["quants"])


# --- refreshing the FILE LIST of a model already in the library --------------
# Live 2026-08-21: 0bserverx/Qwen3.8-27B-Heretic republished with 103 ggufs
# (was 27) after adding -mtp and -multilingual builds. `reprobe` re-read the
# GEOMETRY of one file and never looked at the file list, and `add_model`
# refuses a repo already in the library, so 25 MTP builds were unreachable by
# any route short of deleting the model and losing its calibration.
def _repo_spec(home, files, *, mmproj=None, slug="hybrid-tune"):
    """A spec as `add_model` wrote it, pointing at a real HF repo."""
    import json
    d = home / "custom" / "models"
    d.mkdir(parents=True, exist_ok=True)
    spec = {"slug": slug, "family": "qwen35", "kind": "dense",
            "n_layers": 8, "full_attn_layers": 2, "kv_heads": 2,
            "head_dim": 64, "native_ctx": 262144, "probe_version": 3,
            "ggufs": [dict(repo="acme/spicy", **g) for g in files],
            "capabilities": [], "custom": True}
    if mmproj:
        spec["mmproj"] = dict(repo="acme/spicy", **mmproj)
    (d / f"{slug}.json").write_text(json.dumps(spec), encoding="utf-8")
    return spec


def _rf(names_bytes, mmproj=None):
    return {"ggufs": [{"file": f, "bytes": b} for f, b in names_bytes],
            "mmproj": mmproj, "split_skipped": 0}


def test_refresh_picks_up_ggufs_the_repo_added_after_the_model_was_added():
    """The whole point: -mtp builds published later become reachable."""
    from rigma.models import GgufFile, ModelSpec
    old = ModelSpec(slug="s", family="qwen35", kind="dense", n_layers=8,
                    full_attn_layers=2, kv_heads=2, head_dim=64,
                    native_ctx=262144, custom=True,
                    ggufs=[GgufFile(repo="acme/spicy", file="RVN-Q3_K_M.gguf",
                                    bytes=100, quant="Q3_K_M")])
    new = hangar.merge_repo_files(
        old, _rf([("RVN-Q3_K_M.gguf", 100), ("RVN-Q3_K_M-mtp.gguf", 142)]),
        on_disk=set())
    assert [g.file for g in new.ggufs] == ["RVN-Q3_K_M.gguf",
                                           "RVN-Q3_K_M-mtp.gguf"]


def test_refresh_never_drops_a_gguf_that_is_on_disk():
    """A repo can delete an upload you already downloaded. Forgetting the file
    would orphan gigabytes and break the running server's own spec entry."""
    from rigma.models import GgufFile, ModelSpec
    old = ModelSpec(slug="s", family="qwen35", kind="dense", n_layers=8,
                    full_attn_layers=2, kv_heads=2, head_dim=64,
                    native_ctx=262144, custom=True,
                    ggufs=[GgufFile(repo="acme/spicy", file="gone.gguf",
                                    bytes=100, quant="Q3_K_M")])
    new = hangar.merge_repo_files(old, _rf([("kept.gguf", 100)]),
                                  on_disk={"gone.gguf"})
    assert {g.file for g in new.ggufs} == {"gone.gguf", "kept.gguf"}


def test_refresh_forgets_a_removed_gguf_that_was_never_downloaded():
    """The mirror of the rule above — nothing local, nothing to protect."""
    from rigma.models import GgufFile, ModelSpec
    old = ModelSpec(slug="s", family="qwen35", kind="dense", n_layers=8,
                    full_attn_layers=2, kv_heads=2, head_dim=64,
                    native_ctx=262144, custom=True,
                    ggufs=[GgufFile(repo="acme/spicy", file="gone.gguf",
                                    bytes=100, quant="Q3_K_M")])
    new = hangar.merge_repo_files(old, _rf([("kept.gguf", 100)]), on_disk=set())
    assert [g.file for g in new.ggufs] == ["kept.gguf"]


def test_refresh_preserves_mtp_flags_already_probed():
    """Each flag cost a ranged header read. Re-reading 103 of them to learn
    what we already know is minutes of network for nothing."""
    from rigma.models import GgufFile, ModelSpec
    old = ModelSpec(slug="s", family="qwen35", kind="dense", n_layers=8,
                    full_attn_layers=2, kv_heads=2, head_dim=64,
                    native_ctx=262144, custom=True,
                    ggufs=[GgufFile(repo="acme/spicy", file="a.gguf", bytes=100,
                                    quant="Q3_K_M", mtp=False)])
    new = hangar.merge_repo_files(old, _rf([("a.gguf", 100), ("b.gguf", 142)]),
                                  on_disk=set())
    by = {g.file: g for g in new.ggufs}
    assert by["a.gguf"].mtp is False      # kept, not re-read
    assert by["b.gguf"].mtp is None       # new file: unknown, not assumed


def test_refresh_relabels_across_the_whole_new_set():
    """Labels come from _distinct_quants over ALL files, so adding a file can
    legitimately change the label of one that was already there."""
    from rigma.models import GgufFile, ModelSpec
    old = ModelSpec(slug="s", family="qwen35", kind="dense", n_layers=8,
                    full_attn_layers=2, kv_heads=2, head_dim=64,
                    native_ctx=262144, custom=True,
                    ggufs=[GgufFile(repo="acme/spicy", file="RVN-Q3_K_M.gguf",
                                    bytes=100, quant="Q3_K_M")])
    new = hangar.merge_repo_files(
        old, _rf([("RVN-Q3_K_M.gguf", 100), ("RVN-Q3_K_M-mtp.gguf", 142)]),
        on_disk=set())
    labels = [g.quant for g in new.ggufs]
    assert len(set(labels)) == 2, f"labels collided: {labels}"


def test_refresh_picks_up_an_mmproj_the_repo_gained():
    from rigma.models import GgufFile, ModelSpec
    old = ModelSpec(slug="s", family="qwen35", kind="dense", n_layers=8,
                    full_attn_layers=2, kv_heads=2, head_dim=64,
                    native_ctx=262144, custom=True, mmproj=None,
                    ggufs=[GgufFile(repo="acme/spicy", file="a.gguf",
                                    bytes=100, quant="Q3_K_M")])
    new = hangar.merge_repo_files(
        old, _rf([("a.gguf", 100)],
                 mmproj={"file": "mmproj-F16.gguf", "bytes": 42}),
        on_disk=set())
    assert new.mmproj is not None and new.mmproj.file == "mmproj-F16.gguf"
    assert "vision" in new.capabilities


def test_reprobe_refreshes_the_file_list_even_when_geometry_is_current(
        home, monkeypatch):
    """The owner's exact case. The geometry was already current, so the old
    reprobe returned at the freshness check and never looked at the repo —
    while 76 new ggufs sat there unreachable. Freshness of the GEOMETRY must
    not gate refreshing the INVENTORY; they are separate questions."""
    import json
    (home / "models").mkdir(parents=True, exist_ok=True)
    _hybrid_gguf(home / "models" / "RVN-Q3_K_M.gguf")
    d = home / "custom" / "models"
    d.mkdir(parents=True, exist_ok=True)
    (d / "hybrid-tune.json").write_text(json.dumps(
        {"slug": "hybrid-tune", "family": "qwen35", "kind": "dense",
         "n_layers": 9, "full_attn_layers": 9, "kv_heads": 2, "head_dim": 64,
         "native_ctx": 262144,
         "ggufs": [{"repo": "acme/spicy", "file": "RVN-Q3_K_M.gguf",
                    "bytes": 100, "quant": "Q3_K_M"}],
         "capabilities": [], "custom": True}), encoding="utf-8")

    def _no_header_reads(*a, **k):
        raise AssertionError("reprobe re-read headers it did not need")
    monkeypatch.setattr("rigma.hf_browse.remote_inspect", _no_header_reads)
    monkeypatch.setattr("rigma.hf_browse.repo_files", lambda repo: _rf(
        [("RVN-Q3_K_M.gguf", 100), ("RVN-Q3_K_M-mtp.gguf", 142)]))
    spec = hangar.reprobe("hybrid-tune")
    assert "RVN-Q3_K_M-mtp.gguf" in {g.file for g in spec.ggufs}
    saved = json.loads((d / "hybrid-tune.json").read_text())
    assert len(saved["ggufs"]) == 2, "the refresh was not persisted"


def test_reprobe_offline_does_not_touch_the_repo_listing(home, monkeypatch):
    """--offline means offline: no ranged reads, no listing calls.

    The monkeypatched boom is the negative half; assert the positive half too,
    or `reprobe` returning without doing anything would pass."""
    import json
    (home / "models").mkdir(parents=True, exist_ok=True)
    _hybrid_gguf(home / "models" / "h.gguf")
    _stale_spec(home, "h.gguf")

    def _boom(*a, **k):
        raise AssertionError("offline reprobe listed the repo")
    monkeypatch.setattr("rigma.hf_browse.repo_files", _boom)
    spec = hangar.reprobe("hybrid-tune", allow_remote=False)

    assert spec is not None
    # the stale 9/9 geometry is healed from the LOCAL file: 8 real layers and
    # every 4th full-attention (the helper's block_count/interval)
    assert spec.n_layers == 8 and spec.full_attn_layers == 2, \
        "offline reprobe did not re-read the local header"
    saved = json.loads((home / "custom" / "models"
                        / "hybrid-tune.json").read_text(encoding="utf-8"))
    assert saved["probe_version"] is not None, "the offline refresh was not saved"
    assert {g["file"] for g in saved["ggufs"]} == {"h.gguf"}, \
        "offline reprobe changed the inventory"


# --- variant axes: one row per quant, not one row per file -------------------
# Live 2026-08-21: 0bserverx/Qwen3.8-27B-Heretic ships 103 ggufs that are really
# 29 quants x {multilingual} x {mtp} x {vision}. Rendered flat, the card is a
# 103-row wall. Worse, `extra[:14]` truncated "RVN--MULTILINGUAL" and
# "RVN--MULTILINGUAL-MTP" to the same 14 characters, and that collision tripped
# the last-resort branch, whose [-24:] slices the FRONT off every label in the
# repo: "RVN-IQ3_M-multilingual-mtp" rendered as "N-IQ3_M-MULTILINGUAL-MTP".
def _ara_names():
    """The real shape of the owner's repo, without pasting 103 filenames."""
    quants = ["IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M",
              "Q2_K_S", "Q2_K", "IQ3_XXS", "IQ3_XS", "Q3_K_S", "IQ3_S",
              "IQ3_M", "Q3_K_M", "Q3_K_L", "IQ4_XS", "Q4_K_S", "Q4_K_M",
              "Q5_K_S", "Q5_K_M", "Q6_K", "Q8_0"]
    out = []
    for q in quants:
        for ml in ("", "-multilingual"):
            for mtp in ("", "-mtp"):
                out.append(f"RVN-{q}{ml}{mtp}.gguf")
    out.append("Qwen3.8-27B-Heretic-Q4_K_M.gguf")
    return out


def test_labels_never_start_mid_word():
    """Dropping the uploader's "RVN-" prefix is right; dropping the "RV" off it
    is not. A label must begin at a token boundary of the filename, so
    "RVN-IQ3_M-multilingual-mtp" may render as "IQ3_M ..." but never as
    "N-IQ3_M-MULTILINGUAL-MTP" (which is what shipped)."""
    import re as _re
    from rigma.hangar import _distinct_quants
    names = _ara_names()
    for name, label in zip(names, _distinct_quants(names)):
        tokens = {t.upper() for t in name[:-5].split("-") if t}
        head = _re.split(r"[^A-Za-z0-9_.]+", label)[0].upper()
        assert head in tokens, (
            f"{label!r} starts with {head!r}, which is not a whole token of "
            f"{name!r} — the front was cut off")


def test_labels_stay_unique_across_a_103_file_repo():
    from rigma.hangar import _distinct_quants
    names = _ara_names()
    labels = _distinct_quants(names)
    dupes = {x for x in labels if labels.count(x) > 1}
    assert not dupes, f"collided: {sorted(dupes)}"


def test_variant_axes_collapse_the_repo_to_one_row_per_quant():
    """The point of the whole exercise: 103 files, 22 base quants."""
    from rigma.hangar import quant_variants
    rows = quant_variants(_ara_names())
    bases = {base for base, _ in rows}
    assert len(bases) <= 25, f"still {len(bases)} rows: {sorted(bases)}"
    assert "Q3_K_M" in bases


def test_variant_axes_name_the_variants_they_found():
    from rigma.hangar import quant_variants
    by = dict(zip(_ara_names(), [v for _, v in quant_variants(_ara_names())]))
    assert by["RVN-Q3_K_M.gguf"] == []
    assert by["RVN-Q3_K_M-mtp.gguf"] == ["mtp"]
    assert by["RVN-Q3_K_M-multilingual.gguf"] == ["multilingual"]
    assert by["RVN-Q3_K_M-multilingual-mtp.gguf"] == ["multilingual", "mtp"]


def test_variant_axes_leave_an_ordinary_repo_alone():
    """Most repos have no variants at all. They must not grow an axis."""
    from rigma.hangar import quant_variants
    rows = quant_variants(["m-Q4_K_M.gguf", "m-Q5_K_M.gguf", "m-Q8_0.gguf"])
    assert [b for b, _ in rows] == ["Q4_K_M", "Q5_K_M", "Q8_0"]
    assert all(v == [] for _, v in rows)


def test_the_loaded_ring_survives_a_relabel(home):
    """A quant LABEL is derived from the whole file list, so it changes when
    the repo publishes siblings. Identity has to be the FILE: matching the
    running model on its label meant one refresh silently un-marked the model
    the engine was actually holding (2026-08-21)."""
    from rigma.models import GgufFile, ModelSpec
    spec = ModelSpec(slug="s", family="qwen35", kind="dense", n_layers=8,
                     full_attn_layers=2, kv_heads=2, head_dim=64,
                     native_ctx=262144, custom=True,
                     ggufs=[GgufFile(repo="a/b", file="RVN-Q3_K_L.gguf",
                                     bytes=100, quant="Q3_K_L - mtp")])

    class _Reg:
        models = {"s": spec}
    state = {"model": "s", "quant": "Q3_K_L (RVN)",   # the OLD label
             "gguf": "RVN-Q3_K_L.gguf"}
    assert hangar._running_files(state, _Reg()) == {"RVN-Q3_K_L.gguf"}


def test_the_loaded_ring_still_works_for_state_written_before_the_file_was():
    """Existing installs have no `gguf` in state.json. They must keep working
    off the label until the next launch records the file."""
    from rigma.models import GgufFile, ModelSpec
    spec = ModelSpec(slug="s", family="qwen35", kind="dense", n_layers=8,
                     full_attn_layers=2, kv_heads=2, head_dim=64,
                     native_ctx=262144, custom=True,
                     ggufs=[GgufFile(repo="a/b", file="RVN-Q3_K_L.gguf",
                                     bytes=100, quant="Q3_K_L (RVN)")])

    class _Reg:
        models = {"s": spec}
    state = {"model": "s", "quant": "Q3_K_L (RVN)"}
    assert hangar._running_files(state, _Reg()) == {"RVN-Q3_K_L.gguf"}


def test_list_models_marks_the_running_row_by_file_not_label(home, monkeypatch):
    """list_models had its OWN label comparison, separate from _running_files —
    so fixing one left the amber ring broken anyway. Both must key on the file
    (2026-08-21)."""
    from rigma import state as st
    from rigma.models import GgufFile, ModelSpec
    spec = ModelSpec(slug="s", family="qwen35", kind="dense", n_layers=8,
                     full_attn_layers=2, kv_heads=2, head_dim=64,
                     native_ctx=262144, custom=True,
                     ggufs=[GgufFile(repo="a/b", file="RVN-Q3_K_L.gguf",
                                     bytes=100, quant="Q3_K_L"),
                            GgufFile(repo="a/b", file="RVN-Q3_K_M.gguf",
                                     bytes=90, quant="Q3_K_M")])
    hangar._write_spec(spec)
    monkeypatch.setattr(st, "read_state", lambda: {
        "model": "s", "quant": "Q3_K_L (RVN)",     # a label that no longer exists
        "gguf": "RVN-Q3_K_L.gguf"})
    out = hangar.list_models(Registry.load())
    cards = out["models"] if isinstance(out, dict) else out
    rows = next(c for c in cards if c["slug"] == "s")["quants"]
    assert [r["quant"] for r in rows if r["running"]] == ["Q3_K_L"]


# --- N1/C10: the launch dialog must not show pydantic's prefix ---------------

def test_a_validation_message_drops_only_pydantics_prefix():
    """`set_launch_defaults` turns a ValidationError into the 400 body, which
    the dialog renders verbatim. Pydantic's own "Value error, " prefix is not
    part of the sentence the author wrote, so it is stripped; a message that
    does not carry that exact prefix is untouched, and only ONE is removed."""
    msg = hangar._validation_message
    assert msg({"msg": "Value error, ubatch 8192 exceeds batch 4096: nope"}) == \
        "ubatch 8192 exceeds batch 4096: nope"
    # a message that legitimately starts with something else: unchanged
    assert msg({"msg": "batch and ubatch must be 0 (no opinion) or a "
                       "positive size"}) == \
        "batch and ubatch must be 0 (no opinion) or a positive size"
    # only the exact prefix, and only once
    assert msg({"msg": "Value error, Value error, x"}) == "Value error, x"
    assert msg({"msg": "value error, x"}) == "value error, x"
    # an error dict with no "msg" key still yields a string, not a crash
    assert msg({"type": "value_error"}) == "{'type': 'value_error'}"


# --- N3: the 2048 context floor is one named constant at this site -----------

def test_the_native_ctx_floor_is_a_named_constant():
    """N3: the literal 2048 that floors a probed window lived inline in
    `spec_fields_from_probe`. It is now an ALIAS of `models.MIN_LAUNCH_CTX`,
    the one constant the relaunch raise-to, the `/api/server/ctx` guard and the
    `quant_verdicts` ladder all read, so this site cannot drift from them. The
    value and the behaviour are unchanged."""
    from rigma.models import MIN_LAUNCH_CTX
    assert hangar.MIN_NATIVE_CTX == 2048
    assert hangar.MIN_NATIVE_CTX is MIN_LAUNCH_CTX
    f = {"n_layers": 2, "full_attn_layers": 2, "kv_heads": 2, "head_dim": 64,
         "native_ctx": 512}
    assert hangar.spec_fields_from_probe(f)["native_ctx"] == hangar.MIN_NATIVE_CTX
    # a window above the floor is NOT raised
    f["native_ctx"] = 32768
    assert hangar.spec_fields_from_probe(f)["native_ctx"] == 32768




def test_cli_list_and_rm_do_not_trust_a_dead_engine_record(home, tmp_path):
    """After a crash or a power cut the state file still names a model. `rigma
    status` checks the recorded processes and drops the record; `list` and `rm`
    read it raw, so `list` showed a dead model as running and `rm` refused to
    delete it ("stop or switch first") with nothing running at all."""
    from typer.testing import CliRunner

    from rigma import cli
    from rigma import state as st
    hangar.install_model(_dense_gguf(tmp_path))
    dead = 2**31 - 7          # no such pid on any OS
    st.write_state("spicy-tune-8b", "Q4_K_M", 11500,
                   engine_pid=dead, ui_pid=dead)
    runner = CliRunner()
    res = runner.invoke(cli.app, ["list"])
    assert res.exit_code == 0, res.output
    assert "spicy-tune-8b" in res.output and "running" not in res.output
    st.write_state("spicy-tune-8b", "Q4_K_M", 11500,
                   engine_pid=dead, ui_pid=dead)
    res = runner.invoke(cli.app, ["rm", "spicy-tune-8b", "--yes"])
    assert res.exit_code == 0, res.output
    assert not (home / "models" / "SpicyTune-Q4_K_M.gguf").exists()
