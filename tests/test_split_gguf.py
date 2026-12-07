"""Split GGUFs: one model in N files named `<prefix>-NNNNN-of-NNNNN.gguf`.

Part 1 carries every KV and only its own share of the tensors; llama.cpp is
given part 1 and finds the rest beside it. Synthetic headers only."""
import io
import struct
import threading

import pytest

from rigma import gguf_meta, hangar, hf_browse, runtime
from rigma.gguf_meta import GgufParseError, inspect_gguf, read_tensor_index, split_parts
from rigma.hangar import HangarError
from rigma.models import GgufFile, ModelSpec

T_U16, T_U32, T_I32, T_STR = 2, 4, 5, 8
NAMES = [f"M-Q4_K_M-0000{i}-of-00003.gguf" for i in (1, 2, 3)]


def _s(b):
    return struct.pack("<Q", len(b)) + b


def _kv(key, t, fmt, v):
    body = _s(v) if t == T_STR else struct.pack(fmt, v)
    return _s(key) + struct.pack("<I", t) + body


def _tensor(name, dims, ttype):
    return (_s(name) + struct.pack("<I", len(dims))
            + b"".join(struct.pack("<Q", d) for d in dims)
            + struct.pack("<I", ttype) + struct.pack("<Q", 0))


def _split_kvs(no):
    return [_kv(b"split.no", T_U16, "<H", no),
            _kv(b"split.count", T_U16, "<H", 3),
            _kv(b"split.tensors.count", T_I32, "<i", 3)]


MODEL_KVS = [
    _kv(b"general.architecture", T_STR, None, b"qwen3"),
    _kv(b"general.name", T_STR, None, b"Split Tune 8B"),
    _kv(b"qwen3.block_count", T_U32, "<I", 2),
    _kv(b"qwen3.context_length", T_U32, "<I", 32768),
    _kv(b"qwen3.embedding_length", T_U32, "<I", 1024),
    _kv(b"qwen3.attention.head_count", T_U32, "<I", 16),
    _kv(b"qwen3.attention.head_count_kv", T_U32, "<I", 2),
]
# part 1: attention; part 2: an expert stack; part 3: the MTP head
TENSORS = [_tensor(b"blk.0.attn_q.weight", [10, 10], 0),
           _tensor(b"blk.0.ffn_down_exps.weight", [10, 10, 4], 2),
           _tensor(b"blk.1.nextn.eh_proj.weight", [10], 8)]


def _part(i):
    kvs = (MODEL_KVS if i == 0 else []) + _split_kvs(i)
    return (b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 1)
            + struct.pack("<Q", len(kvs)) + b"".join(kvs) + TENSORS[i]
            + b"\x00" * 512)


def _write_parts(d, which=(0, 1, 2)):
    d.mkdir(parents=True, exist_ok=True)
    for i in which:
        (d / NAMES[i]).write_bytes(_part(i))
    return d / NAMES[0]


def test_split_part_names_follow_llama_cpps_format():
    assert split_parts("q/M-Q2_K-00002-of-00003.gguf") == [
        "q/M-Q2_K-00001-of-00003.gguf", "q/M-Q2_K-00002-of-00003.gguf",
        "q/M-Q2_K-00003-of-00003.gguf"]
    assert split_parts("M-Q2_K.gguf") == ["M-Q2_K.gguf"]


def test_a_split_model_is_read_whole_from_its_first_part(tmp_path):
    """Part 1 alone holds a third of these tensors: its params, its types and
    its "no MTP" would all have been confidently wrong."""
    first = _write_parts(tmp_path)
    idx = read_tensor_index(first)
    assert idx.n_tensors == 3 and idx.types_complete
    assert idx.type_counts == {0: 1, 2: 1, 8: 1}
    assert idx.params == 100 + 400 + 10 and idx.expert_params == 400
    assert idx.bytes_complete
    f = inspect_gguf(first).spec_fields
    assert f["mtp"] is True and f["params"] == 510


def test_a_missing_part_leaves_the_table_unknown_not_partial(tmp_path):
    first = _write_parts(tmp_path, which=(0, 1))
    idx = read_tensor_index(first)
    assert idx.truncated and not idx.types_complete and not idx.bytes_complete
    assert inspect_gguf(first).spec_fields["mtp"] is None    # not False


def test_a_later_part_is_refused_naming_the_first(tmp_path):
    _write_parts(tmp_path)
    with pytest.raises(GgufParseError, match="part 2"):
        inspect_gguf(tmp_path / NAMES[1])


# --- Hugging Face listing and remote probe -----------------------------------

def test_a_complete_split_lists_once_under_its_first_part(monkeypatch):
    tree = [{"path": n, "size": s} for n, s in zip(NAMES, (10, 20, 30))]
    tree += [{"path": "M-Q8_0.gguf", "size": 70},
             {"path": "M-Q2_K-00001-of-00002.gguf", "size": 5}]   # part 2 gone
    monkeypatch.setattr(hf_browse, "_get_json", lambda p, params=None: tree)
    rf = hf_browse.repo_files("x/y")
    rows = {g["file"]: g for g in rf["ggufs"]}
    assert set(rows) == {NAMES[0], "M-Q8_0.gguf"}
    assert rows[NAMES[0]]["bytes"] == 60
    assert rows[NAMES[0]]["part_bytes"] == [10, 20, 30]
    assert "part_bytes" not in rows["M-Q8_0.gguf"]
    assert rf["split_skipped"] == 1


def test_a_split_only_repo_can_be_added(monkeypatch, tmp_path):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    blobs = {n: _part(i) for i, n in enumerate(NAMES)}
    tree = [{"path": n, "size": len(b)} for n, b in blobs.items()]
    monkeypatch.setattr(hf_browse, "_get_json", lambda p, params=None: tree)
    monkeypatch.setattr(hf_browse, "_fetch_head",
                        lambda repo, file, cap: blobs[file])
    spec = hf_browse.add_model("x/y")
    g, = spec.ggufs
    assert g.file == NAMES[0] and g.files == NAMES
    assert g.part_bytes == [len(blobs[n]) for n in NAMES]
    assert g.bytes == sum(g.part_bytes)
    assert g.mtp is True and spec.params == 510
    assert g.quant == "Q4_K_M"


def test_a_remote_probe_without_the_other_parts_is_unknown():
    info = inspect_gguf(io.BytesIO(_part(0)), parts=[io.BytesIO(_part(1))])
    assert info.tensors_truncated and info.spec_fields["mtp"] is None


# --- the library -------------------------------------------------------------

@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def test_install_moves_every_part(home, tmp_path):
    first = _write_parts(tmp_path / "src")
    spec = hangar.install_model(first)
    g, = spec.ggufs
    assert g.file == NAMES[0] and len(g.part_bytes) == 3
    assert all((home / "models" / n).is_file() for n in NAMES)
    assert not any((tmp_path / "src" / n).exists() for n in NAMES)
    assert hangar.gguf_on_disk(g)


def test_install_refuses_a_part_whose_siblings_are_missing(home, tmp_path):
    first = _write_parts(tmp_path / "src", which=(0, 2))
    with pytest.raises(HangarError, match=NAMES[1]):
        hangar.install_model(first)
    assert first.is_file()                                # nothing moved
    assert not (home / "models").exists() or not any((home / "models").iterdir())


def _split_spec(part_bytes=(10, 20, 30)):
    return ModelSpec(slug="s", family="qwen3", kind="dense", n_layers=2,
                     full_attn_layers=2, kv_heads=2, head_dim=64,
                     native_ctx=32768, custom=True,
                     ggufs=[GgufFile(repo="x/y", file=NAMES[0],
                                     bytes=sum(part_bytes), quant="Q4_K_M",
                                     part_bytes=list(part_bytes))])


class _Reg:
    def __init__(self, spec):
        self.models = {spec.slug: spec}


def test_a_part_missing_from_disk_is_not_on_disk(home):
    g = _split_spec().ggufs[0]
    _write_parts(home / "models", which=(0, 1))
    assert not hangar.gguf_on_disk(g)


def test_delete_removes_every_part(home, monkeypatch):
    monkeypatch.setattr("rigma.state.read_state", lambda: None)
    _write_parts(home / "models")
    hangar.delete_file("s", NAMES[0], registry=_Reg(_split_spec()))
    assert not any((home / "models" / n).exists() for n in NAMES)


def test_a_pull_fetches_each_part_with_one_progress_bar(home, monkeypatch):
    seen, done = [], []

    def _fake(repo, file, dest, report, *, expect_bytes=0, sha256=None,
              cancelled=None):
        seen.append((file, expect_bytes))
        report(expect_bytes)
        done.append(hangar._PULLS["s::" + NAMES[0]]["done"])
        return expect_bytes

    monkeypatch.setattr(hangar, "_download_file", _fake)
    monkeypatch.setattr(hangar, "_PULLS", {})
    hangar.start_pull("s", NAMES[0], registry=_Reg(_split_spec()))
    for t in threading.enumerate():
        if t.name == f"pull:{NAMES[0]}":
            t.join(timeout=5)
    assert seen == list(zip(NAMES, (10, 20, 30)))
    assert done == [10, 30, 60]
    assert hangar._PULLS["s::" + NAMES[0]]["status"] == "done"


def test_up_downloads_only_the_missing_parts(home, monkeypatch):
    got = []
    monkeypatch.setattr(runtime, "hf_hub_download",
                        lambda repo_id, filename, local_dir: got.append(filename))
    _write_parts(home / "models", which=(0,))
    path = runtime.ensure_model(_split_spec().ggufs[0])
    assert got == NAMES[1:]
    assert path == home / "models" / NAMES[0]


def test_part_sizes_must_match_the_parts():
    with pytest.raises(ValueError, match="3 part"):
        GgufFile(repo="x/y", file=NAMES[0], bytes=30, quant="Q", part_bytes=[30])


def test_split_upload_is_refused_before_the_body(monkeypatch, tmp_path):
    monkeypatch.setenv("RIGMA_HOME", str(tmp_path))
    from fastapi.testclient import TestClient

    from rigma.serve import build_app
    client = TestClient(build_app(upstream_port=1))
    r = client.post(f"/api/models/upload?filename={NAMES[0]}", content=b"x",
                    headers={"content-length": "1"})
    assert r.status_code == 400 and "by path" in r.json()["error"]
    assert gguf_meta.split_parts(NAMES[0]) == NAMES


def test_a_later_parts_header_is_read_once_not_escalated(monkeypatch):
    """Every later part carries the split keys, and judged against the whole
    model's tensor count it always looked cut short: each one was re-fetched
    at 1, 8, 32 and 64 MB, ~105 MB per part over a phone link."""
    caps = []

    def _fetch(repo, file, cap):
        caps.append((file, cap))
        blob = _part(NAMES.index(file))
        return blob + b"\x00" * (cap * 2**20 - len(blob))    # a multi-GB part

    monkeypatch.setattr(hf_browse, "_fetch_head", _fetch)
    hf_browse.remote_inspect("x/y", NAMES[0])
    assert [c for f, c in caps if f != NAMES[0]] == [1, 1]


def test_a_renamed_first_part_is_refused(home, tmp_path):
    """llama.cpp finds the other parts by part 1's name, so a renamed part 1
    installs as a model no engine can load."""
    src = tmp_path / "src"
    _write_parts(src)
    renamed = src / "M-Q4_K_M.gguf"
    (src / NAMES[0]).rename(renamed)
    with pytest.raises(HangarError, match="-00001-of-"):
        hangar.install_model(renamed)
    assert renamed.is_file()
