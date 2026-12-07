"""Hangar: GGUF header parsing for custom-model import."""
import io
import struct

import pytest

from rigma.gguf_meta import GgufParseError, inspect_gguf, read_metadata

T_U32, T_F32, T_BOOL, T_STR, T_ARR, T_U64 = 4, 6, 7, 8, 9, 10


def _s(text: bytes) -> bytes:
    return struct.pack("<Q", len(text)) + text


def _kv_u32(key: bytes, val: int) -> bytes:
    return _s(key) + struct.pack("<I", T_U32) + struct.pack("<I", val)


def _kv_str(key: bytes, val: bytes) -> bytes:
    return _s(key) + struct.pack("<I", T_STR) + _s(val)


def _kv_arr_u32(key: bytes, vals: list[int]) -> bytes:
    body = b"".join(struct.pack("<I", v) for v in vals)
    return (_s(key) + struct.pack("<I", T_ARR)
            + struct.pack("<I", T_U32) + struct.pack("<Q", len(vals)) + body)


def _kv_arr_str(key: bytes, vals: list[bytes]) -> bytes:
    body = b"".join(_s(v) for v in vals)
    return (_s(key) + struct.pack("<I", T_ARR)
            + struct.pack("<I", T_STR) + struct.pack("<Q", len(vals)) + body)


def _tensor(name: bytes, dims: list[int], ttype: int = 0) -> bytes:
    """One tensor-info record: name, rank, dims, ggml type, data offset."""
    return (_s(name) + struct.pack("<I", len(dims))
            + b"".join(struct.pack("<Q", d) for d in dims)
            + struct.pack("<I", ttype) + struct.pack("<Q", 0))


def _gguf(kvs: list[bytes], tensors: list[bytes] | None = None) -> bytes:
    tensors = tensors or []
    return (b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors))
            + struct.pack("<Q", len(kvs)) + b"".join(kvs) + b"".join(tensors))


def _write(tmp_path, kvs, name="m.gguf", tensors=None):
    p = tmp_path / name
    p.write_bytes(_gguf(kvs, tensors))
    return p


DENSE = [
    _kv_str(b"general.architecture", b"qwen3"),
    _kv_str(b"general.name", b"Spicy Tune 8B"),
    _kv_u32(b"qwen3.block_count", 8),
    _kv_u32(b"qwen3.context_length", 32768),
    _kv_u32(b"qwen3.embedding_length", 1024),
    _kv_u32(b"qwen3.attention.head_count", 16),
    _kv_u32(b"qwen3.attention.head_count_kv", 2),
    # huge-vocab stand-in: must be skipped, not held in memory
    _kv_arr_str(b"tokenizer.ggml.tokens", [b"a"] * 3000),
    _kv_str(b"tokenizer.chat_template",
            b"{% if tools %}...{% endif %}<think>"),
]


def test_read_metadata_skips_vocab_and_keeps_scalars(tmp_path):
    meta = read_metadata(_write(tmp_path, DENSE))
    assert meta["general.name"] == "Spicy Tune 8B"
    assert meta["qwen3.block_count"] == 8
    assert "tokenizer.ggml.tokens" not in meta   # skipped, not stored
    assert "tool" in meta["tokenizer.chat_template"]


def test_inspect_dense_spec_fields(tmp_path):
    info = inspect_gguf(_write(tmp_path, DENSE))
    assert not info.is_mmproj
    assert info.name == "Spicy Tune 8B"
    assert info.spec_fields["n_layers"] == 8
    assert info.spec_fields["full_attn_layers"] == 8
    assert info.spec_fields["kv_heads"] == 2
    assert info.spec_fields["head_dim"] == 64       # 1024 / 16
    assert info.spec_fields["native_ctx"] == 32768
    assert info.spec_fields["kind"] == "dense"
    assert set(info.capabilities) == {"tools", "thinking"}


def test_inspect_hybrid_kv_array_counts_full_attn_layers(tmp_path):
    kvs = [
        _kv_str(b"general.architecture", b"hyb"),
        _kv_u32(b"hyb.block_count", 6),
        _kv_u32(b"hyb.context_length", 8192),
        _kv_u32(b"hyb.embedding_length", 512),
        _kv_u32(b"hyb.attention.head_count", 8),
        # per-layer kv heads: zeros are linear-attention layers
        _kv_arr_u32(b"hyb.attention.head_count_kv", [0, 2, 0, 2, 0, 2]),
    ]
    info = inspect_gguf(_write(tmp_path, kvs))
    assert info.spec_fields["kv_heads"] == 2
    assert info.spec_fields["full_attn_layers"] == 3


def _qwen35(interval, blocks=65):
    """Qwen3.5/3.8 shape: SSM layers interleaved with full-attention ones, and
    the pattern declared as ONE NUMBER — with a SCALAR kv head count, not the
    per-layer table the other hybrids use."""
    kvs = [
        _kv_str(b"general.architecture", b"qwen35"),
        _kv_u32(b"qwen35.block_count", blocks),
        _kv_u32(b"qwen35.context_length", 262144),
        _kv_u32(b"qwen35.embedding_length", 5120),
        _kv_u32(b"qwen35.attention.head_count", 24),
        _kv_u32(b"qwen35.attention.head_count_kv", 4),      # scalar!
        _kv_u32(b"qwen35.attention.key_length", 256),
        _kv_u32(b"qwen35.ssm.state_size", 128),
    ]
    if interval:
        kvs.append(_kv_u32(b"qwen35.full_attention_interval", interval))
    return kvs


def test_full_attention_interval_is_honoured_with_a_scalar_kv_count(tmp_path):
    """Live 2026-07-30: Qwen3.8-27B read as 65-of-65 full-attention layers,
    overestimating its KV cache 4x and pinning it to 8K on a 16GB card. The
    hybrid branches above only fire when head_count_kv is a LIST; this model
    ships a scalar plus `full_attention_interval`, so it fell through to
    "every layer is full attention"."""
    info = inspect_gguf(_write(tmp_path, _qwen35(interval=4)))
    assert info.spec_fields["n_layers"] == 65
    assert info.spec_fields["full_attn_layers"] == 16      # 65 // 4, not 65
    assert info.spec_fields["kv_heads"] == 4
    assert info.spec_fields["head_dim"] == 256


def test_a_scalar_kv_count_without_an_interval_is_still_all_full_attention(
        tmp_path):
    # the ordinary dense case must not regress into claiming a hybrid
    info = inspect_gguf(_write(tmp_path, _qwen35(interval=None)))
    assert info.spec_fields["full_attn_layers"] == 65


@pytest.mark.parametrize("interval,blocks,want", [
    (1, 40, 40),      # interval 1 = every layer, i.e. not hybrid at all
    (2, 40, 20),
    (4, 64, 16),
    (6, 60, 10),
    (8, 4, 1),        # never zero, or KV per token becomes 0 and everything "fits"
])
def test_interval_layer_counts(tmp_path, interval, blocks, want):
    info = inspect_gguf(_write(tmp_path, _qwen35(interval, blocks)))
    assert info.spec_fields["full_attn_layers"] == want


def test_the_interval_fix_shrinks_the_kv_cache_it_was_overstating(tmp_path):
    """The fix is only worth anything if it moves the number that gates
    context. 4x less cache per token is 4x more context in the same VRAM."""
    from rigma.models import CachePolicy, GgufFile, ModelSpec
    from rigma.resolve import kv_bytes_per_token

    def spec_for(kvs):
        f = inspect_gguf(_write(tmp_path, kvs)).spec_fields
        return ModelSpec(slug="s", family="f", kind="dense",
                         n_layers=f["n_layers"],
                         full_attn_layers=f["full_attn_layers"],
                         kv_heads=f["kv_heads"], head_dim=f["head_dim"],
                         native_ctx=f["native_ctx"],
                         cache_type_policy=CachePolicy(),
                         ggufs=[GgufFile(repo="r", file="a.gguf", bytes=1,
                                         quant="Q4_K_M")])
    fixed = kv_bytes_per_token(spec_for(_qwen35(4)), "q8_0", "q8_0")
    naive = kv_bytes_per_token(spec_for(_qwen35(None)), "q8_0", "q8_0")
    assert naive / fixed == pytest.approx(65 / 16, rel=0.01)


def test_inspect_moe_detected(tmp_path):
    kvs = DENSE[:-2] + [_kv_u32(b"qwen3.expert_count", 64),
                        _kv_u32(b"qwen3.expert_used_count", 8)]
    info = inspect_gguf(_write(tmp_path, kvs))
    assert info.spec_fields["kind"] == "moe"


def test_inspect_mmproj_detected(tmp_path):
    kvs = [_kv_str(b"general.architecture", b"clip"),
           _kv_u32(b"clip.vision.image_size", 768)]
    info = inspect_gguf(_write(tmp_path, kvs))
    assert info.is_mmproj


def test_not_a_gguf_raises(tmp_path):
    p = tmp_path / "x.gguf"
    p.write_bytes(b"NOPE" + b"\x00" * 64)
    with pytest.raises(GgufParseError):
        read_metadata(p)


# --- 06R3-8: the version check was a floor only ------------------------------

def _gguf_version(version: int, kvs=()) -> bytes:
    return (b"GGUF" + struct.pack("<I", version) + struct.pack("<Q", 0)
            + struct.pack("<Q", len(kvs)) + b"".join(kvs))


def test_the_versions_this_reader_implements_are_accepted():
    """v2 and v3 share the layout this reader parses; both must still load."""
    for version in (2, 3):
        info = inspect_gguf(io.BytesIO(_gguf_version(version, DENSE)))
        assert info.spec_fields["n_layers"] == 8


@pytest.mark.parametrize("version", [0, 1, 4, 5, 100, 2**32 - 1])
def test_an_unknown_gguf_version_is_refused_by_name(version):
    """06R3-8: `if version < 2` accepted EVERY later version, so a v4+ header was
    parsed as if it were v2/v3 and every field was silently wrong. The layouts
    this module implements are exactly v2 and v3 — both pinned engines define
    GGUF_VERSION 3 (mainline b9867 ggml/include/gguf.h and
    gguf-py/gguf/constants.py; PrismML 87268f77 likewise), so v4 is not a newer
    file this reader understands. Refuse it and say which version it was."""
    with pytest.raises(GgufParseError, match=rf"version {version}"):
        read_metadata(io.BytesIO(_gguf_version(version, DENSE)))


def test_corrupt_string_length_raises_instead_of_hanging(tmp_path):
    bad = (b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0)
           + struct.pack("<Q", 1)
           + struct.pack("<Q", 2**62) + b"xx")   # absurd key length
    p = tmp_path / "bad.gguf"
    p.write_bytes(bad)
    with pytest.raises(GgufParseError):
        read_metadata(p)


def test_nested_array_bomb_raises_instead_of_recursion_error(tmp_path):
    """Review 2026-07-17: arrays-of-arrays a few hundred deep must be a clean
    GgufParseError, not a RecursionError escaping install_model's handler."""
    depth = 400
    body = struct.pack("<I", T_ARR)              # value type: array
    for _ in range(depth - 1):                   # each level: elem=array, n=1
        body += struct.pack("<I", T_ARR) + struct.pack("<Q", 1)
    body += struct.pack("<I", T_U32) + struct.pack("<Q", 0)   # innermost: u32[0]
    kv = _s(b"bomb") + body
    p = tmp_path / "bomb.gguf"
    p.write_bytes(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0)
                  + struct.pack("<Q", 1) + kv)
    with pytest.raises(GgufParseError, match="nesting"):
        read_metadata(p)


def _kv_arr_bool(key, vals):
    T_BOOL_ = 7
    body = b"".join(struct.pack("<B", 1 if v else 0) for v in vals)
    return (_s(key) + struct.pack("<I", T_ARR)
            + struct.pack("<I", T_BOOL_) + struct.pack("<Q", len(vals)) + body)


def test_sliding_window_counts_only_global_layers(tmp_path):
    """Live find 2026-07-18 (Gemma4 26B-A4B): SWA models keep a ctx-scaling KV
    only on their GLOBAL layers. Counting all layers overestimates KV ~6x and
    caps context far too low."""
    # 6 layers: every 6th is global (sliding_window_pattern False); global
    # layers have 2 kv heads, windowed have 8
    kvs = [
        _kv_str(b"general.architecture", b"gemma4"),
        _kv_u32(b"gemma4.block_count", 6),
        _kv_u32(b"gemma4.context_length", 262144),
        _kv_u32(b"gemma4.embedding_length", 2816),
        _kv_u32(b"gemma4.attention.head_count", 16),
        _kv_u32(b"gemma4.attention.key_length", 512),
        _kv_arr_u32(b"gemma4.attention.head_count_kv", [8, 8, 8, 8, 8, 2]),
        _kv_arr_bool(b"gemma4.attention.sliding_window_pattern",
                     [True, True, True, True, True, False]),
        _kv_u32(b"gemma4.expert_count", 128),
    ]
    info = inspect_gguf(_write(tmp_path, kvs))
    assert info.spec_fields["full_attn_layers"] == 1     # only the 1 global layer
    assert info.spec_fields["kv_heads"] == 2             # global layer's kv heads
    assert info.spec_fields["head_dim"] == 512
    assert info.spec_fields["kind"] == "moe"


def test_no_swa_pattern_still_counts_nonzero_kv_layers(tmp_path):
    """A DeltaNet-style per-layer table without an SWA pattern keeps the old
    'zeros are linear-attention' behaviour."""
    kvs = [
        _kv_str(b"general.architecture", b"hyb"),
        _kv_u32(b"hyb.block_count", 6),
        _kv_u32(b"hyb.context_length", 8192),
        _kv_u32(b"hyb.embedding_length", 512),
        _kv_u32(b"hyb.attention.head_count", 8),
        _kv_arr_u32(b"hyb.attention.head_count_kv", [0, 2, 0, 2, 0, 2]),
    ]
    info = inspect_gguf(_write(tmp_path, kvs))
    assert info.spec_fields["full_attn_layers"] == 3
    assert info.spec_fields["kv_heads"] == 2


# --- MTP: the tensor table decides, not the header ---------------------------
_MTP_KVS = [
    _kv_str(b"general.architecture", b"qwen35moe"),
    _kv_str(b"general.name", b"Test MTP"),
    _kv_u32(b"qwen35moe.block_count", 5),          # 4 real layers + 1 MTP block
    _kv_u32(b"qwen35moe.context_length", 4096),
    _kv_u32(b"qwen35moe.embedding_length", 512),
    _kv_u32(b"qwen35moe.attention.head_count", 8),
    _kv_u32(b"qwen35moe.attention.head_count_kv", 2),
    _kv_u32(b"qwen35moe.attention.key_length", 64),
    _kv_u32(b"qwen35moe.expert_count", 8),
    _kv_u32(b"qwen35moe.expert_used_count", 2),
    _kv_u32(b"qwen35moe.nextn_predict_layers", 1),
    _kv_str(b"tokenizer.chat_template", b"tool <think>"),
]
_MTP_TENSORS = [
    _tensor(b"blk.0.attn_q.weight", [512, 512]),
    _tensor(b"blk.4.attn_q.weight", [512, 512]),
    _tensor(b"blk.4.nextn.eh_proj.weight", [1024, 512]),
]


def test_mtp_verified_from_tensor_table(tmp_path):
    info = inspect_gguf(_write(tmp_path, _MTP_KVS, tensors=_MTP_TENSORS))
    assert info.spec_fields["mtp"] is True
    assert "mtp" in info.capabilities
    assert "tools" in info.capabilities        # existing detection untouched


def test_header_claims_mtp_but_tensors_do_not_carry_it(tmp_path):
    """nextn_predict_layers is copied from the source config and survives a
    conversion that dropped the tensors. Trusting it promises llama.cpp a draft
    head that isn't there — which resets the GPU driver instead of erroring."""
    stripped = [t for t in _MTP_TENSORS if b"nextn" not in t]
    info = inspect_gguf(_write(tmp_path, _MTP_KVS, tensors=stripped))
    assert info.spec_fields["mtp"] is False
    assert "mtp" not in info.capabilities      # the file overrules the header


def test_mtp_block_is_not_counted_as_a_decoder_layer(tmp_path):
    """block_count includes the MTP block. Counting it made one model read as
    two: the same architecture reported 65 layers where the MTP block was kept
    and 64 where it was dropped."""
    info = inspect_gguf(_write(tmp_path, _MTP_KVS, tensors=_MTP_TENSORS))
    assert info.spec_fields["n_layers"] == 4       # 5 blocks - 1 MTP block
    assert info.spec_fields["mtp_layers"] == 1


def test_no_tensor_table_leaves_mtp_unknown_not_absent(tmp_path):
    """A ranged read cut short cannot tell 'no MTP' from 'not read that far'."""
    import io
    blob = _gguf(_MTP_KVS, _MTP_TENSORS)
    truncated = blob[:len(blob) - 20]
    info = inspect_gguf(io.BytesIO(truncated))
    assert info.spec_fields["mtp"] is None
    assert info.tensors_truncated is True
    assert "mtp" in info.capabilities          # falls back to the header claim


def test_parameter_and_expert_counts_come_from_tensor_dims(tmp_path):
    tensors = [
        _tensor(b"blk.0.attn_q.weight", [10, 10]),        # 100
        _tensor(b"blk.0.ffn_down_exps.weight", [10, 10, 4]),   # 400 expert
    ]
    info = inspect_gguf(_write(tmp_path, _MTP_KVS, tensors=tensors))
    assert info.spec_fields["params"] == 500
    assert info.spec_fields["expert_params"] == 400


# --- 06R3-9: a tensor dimension that overflows is not a plausible count ------

def test_an_overflowing_tensor_dimension_is_refused_not_multiplied(tmp_path):
    """06R3-9: rank 8 with every dim 2**64-1 multiplied out to a 3.4e153-element
    count. Python has no overflow, so the number survived every downstream
    ratio — `moe_from_probe` kept a plausible-looking expert share and
    `measured_bpw` reported a -100% drift as a real finding. A file with more
    than _MAX_PARAMS elements is corrupt, and the parse must say so."""
    tensors = [_tensor(b"blk.0.attn_q.weight", [2**64 - 1] * 8)]
    with pytest.raises(GgufParseError, match="implausible tensor size"):
        inspect_gguf(_write(tmp_path, DENSE, tensors=tensors))


def test_a_large_but_real_tensor_table_still_counts(tmp_path):
    """The bound must not clip a real file: a 67M-element projection and a
    134M-element expert stack are ordinary."""
    tensors = [
        _tensor(b"blk.0.attn_q.weight", [8192, 8192]),
        _tensor(b"blk.0.ffn_down_exps.weight", [4096, 4096, 8]),
    ]
    info = inspect_gguf(_write(tmp_path, DENSE, tensors=tensors))
    assert info.spec_fields["params"] == 8192 * 8192 + 4096 * 4096 * 8


# --- an absent chat template is not a finding about the model ----------------
def test_missing_chat_template_is_reported_not_silently_empty(tmp_path):
    kvs = [k for k in _MTP_KVS if b"chat_template" not in k]
    info = inspect_gguf(_write(tmp_path, kvs, tensors=_MTP_TENSORS))
    assert info.spec_fields["has_template"] is False
    assert "tools" not in info.capabilities
    assert "thinking" not in info.capabilities


def test_template_present_but_featureless_is_distinguishable(tmp_path):
    kvs = [k for k in _MTP_KVS if b"chat_template" not in k]
    kvs.append(_kv_str(b"tokenizer.chat_template", b"{{ messages }}"))
    info = inspect_gguf(_write(tmp_path, kvs, tensors=_MTP_TENSORS))
    assert info.spec_fields["has_template"] is True   # evidence exists...
    assert "tools" not in info.capabilities           # ...and says no tools


@pytest.mark.parametrize("template,cap", [
    (b"<think>", "thinking"),
    (b"reasoning_content", "thinking"),
    (b"enable_thinking", "thinking"),
    (b"<|channel|>analysis", "thinking"),
    (b"tool_calls", "tools"),
    (b"function_call", "tools"),
])
def test_capability_needles_cover_real_template_dialects(tmp_path, template, cap):
    kvs = [k for k in _MTP_KVS if b"chat_template" not in k]
    kvs.append(_kv_str(b"tokenizer.chat_template", template))
    info = inspect_gguf(_write(tmp_path, kvs, tensors=_MTP_TENSORS))
    assert cap in info.capabilities


# --- A2d: an unrecognised recurrent geometry is UNKNOWN, not zero -------------
#
# The fit charges the hybrid's per-sequence RS buffer (A2). Three header shapes
# gave it a confident zero instead: a pure-Mamba header (ssm.* and no attention
# pattern at all), an explicit `attention.recurrent_layers` array (whose
# semantics this module does not model), and a partial ssm.* set (which charges
# S and silently drops R). Each now reports `rs_geometry_unknown` so the fit
# says `rs=unknown` rather than reading the model as dense.

def _mamba_kvs():
    return [
        _kv_str(b"general.architecture", b"mamba"),
        _kv_u32(b"mamba.block_count", 48),
        _kv_u32(b"mamba.context_length", 32768),
        _kv_u32(b"mamba.embedding_length", 2048),
        _kv_u32(b"mamba.ssm.state_size", 128),
        _kv_u32(b"mamba.ssm.inner_size", 4096),
        _kv_u32(b"mamba.ssm.conv_kernel", 4),
        _kv_u32(b"mamba.ssm.group_count", 1),
    ]


def test_a_pure_mamba_header_is_not_read_as_dense(tmp_path):
    """No attention keys and a complete ssm.* geometry. There is no pattern to
    count recurrent layers from, so the count is unknown — and the old code
    derived 0, read the file as dense with a zero-width KV cache, and charged no
    RS buffer at all."""
    f = inspect_gguf(_write(tmp_path, _mamba_kvs())).spec_fields
    assert f["recurrent_layers"] == 0          # not derivable from this header
    assert f["rs_geometry_unknown"] is True    # ... so it must not be a zero


def test_an_explicit_recurrent_layers_array_is_not_ignored(tmp_path):
    """A header that names its recurrent layers explicitly. This module does not
    model that shape (indices? booleans? a count?), so it must not invent a
    number from it — and it must not report nothing, which is what it did."""
    kvs = [
        _kv_str(b"general.architecture", b"hyb2"),
        _kv_u32(b"hyb2.block_count", 8),
        _kv_u32(b"hyb2.context_length", 8192),
        _kv_u32(b"hyb2.embedding_length", 512),
        _kv_u32(b"hyb2.attention.head_count", 8),
        _kv_u32(b"hyb2.attention.head_count_kv", 2),
        _kv_arr_u32(b"hyb2.attention.recurrent_layers", [1, 3, 5]),
    ]
    f = inspect_gguf(_write(tmp_path, kvs)).spec_fields
    assert f["recurrent_layers"] == 0
    assert f["rs_geometry_unknown"] is True


def test_a_partial_ssm_geometry_is_unknown_not_s_only(tmp_path):
    """state_size + inner_size size S, but conv_kernel + group_count are missing,
    so R would silently be zero: a real under-charge with no note. (The count is
    known here; the buffer is not.)"""
    kvs = _qwen35(interval=4) + [
        _kv_u32(b"qwen35.ssm.inner_size", 6144),
    ]
    f = inspect_gguf(_write(tmp_path, kvs)).spec_fields
    assert f["recurrent_layers"] == 49         # 65 - 65//4, from the interval
    assert f["ssm_state_size"] and f["ssm_inner_size"]
    assert not (f["ssm_conv_kernel"] and f["ssm_group_count"])
    assert f["rs_geometry_unknown"] is True


def test_a_fully_declared_hybrid_geometry_is_known(tmp_path):
    """The negative control: the owner's real qwen35 shape must NOT be flagged,
    or every hybrid would lose its RS charge."""
    kvs = _qwen35(interval=4) + [
        _kv_u32(b"qwen35.ssm.inner_size", 6144),
        _kv_u32(b"qwen35.ssm.conv_kernel", 4),
        _kv_u32(b"qwen35.ssm.group_count", 16),
    ]
    f = inspect_gguf(_write(tmp_path, kvs)).spec_fields
    assert f["recurrent_layers"] == 49
    assert f["rs_geometry_unknown"] is False


def test_a_dense_header_is_not_flagged_as_unknown(tmp_path):
    f = inspect_gguf(_write(tmp_path, DENSE)).spec_fields
    assert f["rs_geometry_unknown"] is False


def test_the_unknown_flag_reaches_the_spec_and_the_fit(tmp_path):
    """End to end through the one plumbing function install and heal share:
    probe -> spec_fields_from_probe -> ModelSpec -> recurrent_state_unknown."""
    from rigma.hangar import spec_fields_from_probe
    from rigma.models import CachePolicy, GgufFile, ModelSpec
    from rigma.resolve import recurrent_state_unknown

    f = inspect_gguf(_write(tmp_path, _mamba_kvs())).spec_fields
    spec = ModelSpec(slug="m", family="mamba", kind="dense",
                     cache_type_policy=CachePolicy(),
                     ggufs=[GgufFile(repo="local", file="m.gguf", bytes=1,
                                     quant="Q4_K_M")],
                     **spec_fields_from_probe(f))
    assert spec.rs_geometry_unknown is True
    assert recurrent_state_unknown(spec)


# --- speculative draft heads: which member of the family is this file? ------
#
# llama.cpp gives the whole DFlash family ONE arch string (`dflash`) and decides
# the variant from the tensors the file actually contains — master
# gguf-py/gguf/constants.py, MODEL_ARCH.DFLASH — so the file's own table is the
# only honest answer. Getting it wrong is not cosmetic: `--spec draft-dspark`
# against a plain DFlash sidecar is a load failure at best, and the modes that
# need a head the file lacks are a Vulkan driver-reset loop.

def _dflash_kvs(arch=b"dflash"):
    return [_kv_str(b"general.architecture", arch),
            _kv_u32(arch + b".block_count", 4),
            _kv_u32(arch + b".context_length", 32768),
            _kv_u32(arch + b".embedding_length", 256),
            _kv_u32(arch + b".attention.head_count", 8),
            _kv_u32(arch + b".attention.head_count_kv", 2)]


def test_a_dflash_file_with_no_variant_tensors_is_plain_dflash(tmp_path):
    p = _write(tmp_path, _dflash_kvs(),
               tensors=[_tensor(b"blk.0.attn_q.weight", [256, 256])])
    assert inspect_gguf(p).spec_fields["draft_head"] == "dflash"


def test_the_convolutions_and_selector_make_it_dflash2(tmp_path):
    p = _write(tmp_path, _dflash_kvs(), tensors=[
        _tensor(b"blk.0.attn_conv_base.weight", [256]),
        _tensor(b"blk.0.ffn_conv_proj.weight", [256, 256]),
        _tensor(b"selector_hidden.weight", [256, 256]),
    ])
    assert inspect_gguf(p).spec_fields["draft_head"] == "dflash2"


def test_the_mainline_markov_head_makes_it_dspark(tmp_path):
    p = _write(tmp_path, _dflash_kvs(), tensors=[
        _tensor(b"markov_w1.weight", [256, 64]),
        _tensor(b"markov_w2.weight", [64, 256]),
        _tensor(b"conf_proj.weight", [1, 256]),
    ])
    assert inspect_gguf(p).spec_fields["draft_head"] == "dspark"


def test_the_prismml_markov_names_are_their_own_lineage(tmp_path):
    """The fork declares its own DSpark arch and tensor names (PrismML-Eng
    llama.cpp 87268f77, prism-arch.h), so a file converted for one lineage must
    not be reported as the other — the two are not known to interchange."""
    p = _write(tmp_path, _dflash_kvs(), tensors=[
        _tensor(b"markov_head_a.weight", [256, 64]),
        _tensor(b"confidence_head.weight", [1, 256]),
    ])
    assert inspect_gguf(p).spec_fields["draft_head"] == "dspark-prism"


def test_dspark_outranks_dflash2_when_both_markers_are_present(tmp_path):
    # DSpark is a DFlash backbone plus heads; the more specific answer wins so a
    # user is never told "dflash2" about a file that needs the DSpark loader.
    p = _write(tmp_path, _dflash_kvs(), tensors=[
        _tensor(b"selector_hidden.weight", [256, 256]),
        _tensor(b"markov_w1.weight", [256, 64]),
    ])
    assert inspect_gguf(p).spec_fields["draft_head"] == "dspark"


def test_eagle3_is_detected_by_its_two_exact_names(tmp_path):
    p = _write(tmp_path, _dflash_kvs(b"eagle3"),
               tensors=[_tensor(b"d2t.weight", [128]),
                        _tensor(b"fc.weight", [512, 256])])
    assert inspect_gguf(p).spec_fields["draft_head"] == "eagle3"


def test_a_target_file_with_nextn_tensors_still_reports_mtp(tmp_path):
    kvs = [_kv_str(b"general.architecture", b"qwen3next"),
           _kv_u32(b"qwen3next.block_count", 8)]
    p = _write(tmp_path, kvs, tensors=[_tensor(b"blk.0.nextn.proj.weight", [8])])
    assert inspect_gguf(p).spec_fields["draft_head"] == "mtp"


def test_a_short_name_is_not_matched_inside_a_longer_one(tmp_path):
    """`fc` and `d2t` are exact names: a substring rule would call any file with
    an `fc1` tensor an EAGLE-3 draft."""
    p = _write(tmp_path, _dflash_kvs(),
               tensors=[_tensor(b"blk.0.fc1.weight", [8]),
                        _tensor(b"blk.0.fc2.weight", [8])])
    assert inspect_gguf(p).spec_fields["draft_head"] == "dflash"


def test_a_truncated_table_claims_no_draft_head():
    """Absence proves nothing about a table that was cut short — the same rule
    `has_mtp` follows, and the reason both return None rather than False."""
    from rigma.gguf_meta import TensorIndex
    idx = TensorIndex(truncated=True, draft_head_tensors={"dflash2": 3})
    assert idx.draft_head is None


def _qwen4_like(pattern):
    """qwen4exp's shape: the interval AND a per-layer bool array, scalar kv."""
    return _qwen35(interval=4, blocks=40) + [
        _kv_u32(b"qwen35.ssm.inner_size", 4096),
        _kv_u32(b"qwen35.ssm.conv_kernel", 4),
        _kv_u32(b"qwen35.ssm.group_count", 16),
        _kv_arr_bool(b"qwen35.attention.recurrent_layers", pattern),
    ]


def test_a_recurrent_array_that_agrees_with_the_interval_is_known(tmp_path):
    """Qwen4 declares both; the array says what the interval says, so neither
    the RS nor the KV charge is a guess (they read `unknown(est ..)` before)."""
    agree = [(i + 1) % 4 != 0 for i in range(41)]       # + an MTP block
    f = inspect_gguf(_write(tmp_path, _qwen4_like(agree))).spec_fields
    assert f["recurrent_layers"] == 30 and f["full_attn_layers"] == 10
    assert f["rs_geometry_unknown"] is False
    assert f["kv_geometry_unknown"] is False


def test_a_recurrent_array_that_disagrees_stays_unknown(tmp_path):
    other = [i % 2 == 0 for i in range(40)]
    f = inspect_gguf(_write(tmp_path, _qwen4_like(other))).spec_fields
    assert f["rs_geometry_unknown"] is True
    assert f["kv_geometry_unknown"] is True


# --- Qwen4's lazily read n-gram table is not weights the fit must hold --------

def _tensor_at(name: bytes, dims: list[int], ttype: int, offset: int) -> bytes:
    return (_s(name) + struct.pack("<I", len(dims))
            + b"".join(struct.pack("<Q", d) for d in dims)
            + struct.pack("<I", ttype) + struct.pack("<Q", offset))


def _lazy_file(tmp_path):
    """per_layer_token_embd 0..4000, an expert stack 4000..6000, attn 6000..7000.
    The table's size is made to clear the lazy threshold by the caller."""
    tensors = [
        _tensor_at(b"per_layer_token_embd.weight", [10, 100], 6, 0),
        _tensor_at(b"blk.0.ffn_down_exps.weight", [10, 10, 4], 0, 4000),
        _tensor_at(b"blk.0.attn_q.weight", [10, 10], 0, 6000),
    ]
    p = tmp_path / "lazy.gguf"
    blob = _gguf(_MTP_KVS, tensors)
    p.write_bytes(blob + b"\0" * 7000)
    return p


def test_a_table_over_the_lazy_threshold_is_reported_and_leaves_moe_totals(
        tmp_path, monkeypatch):
    """The table is 10.9-14 GB of a real Qwen4 file and holds no VRAM or RAM;
    counting its params made a 35.9B/~3B-active model read 56.4B/~24B."""
    from rigma import gguf_meta
    from rigma.hangar import moe_from_probe
    monkeypatch.setattr(gguf_meta, "_LAZY_MIN_BYTES", 1000)
    f = inspect_gguf(_lazy_file(tmp_path)).spec_fields
    assert f["lazy_params"] == 1000
    assert f["lazy_bytes"] == 4000
    assert f["params"] == 1000 + 400 + 100      # params keeps meaning "all of them"
    f = dict(f, kind="moe", expert_used=1, experts=4)
    moe = moe_from_probe(f, 0)
    assert moe.total_b == round(500 / 1e9, 2)
    assert moe.expert_weight_fraction == round(400 / 500, 3)


def test_a_table_under_the_lazy_threshold_is_still_resident(tmp_path):
    """llama.cpp only reads a tensor lazily over 4 GiB; a smaller one loads."""
    f = inspect_gguf(_lazy_file(tmp_path)).spec_fields
    assert f["lazy_params"] == 0 and f["lazy_bytes"] == 0


def test_a_ranged_read_sizes_the_lazy_table_from_its_dims(monkeypatch):
    """A remote probe has no file length, so there is no next offset to measure
    the table by; it used to report 0 and the fit charged the table whole.
    Type 6 (Q5_0) is 22 bytes per 32 elements: 1024 elements -> 704 bytes."""
    from rigma import gguf_meta
    monkeypatch.setattr(gguf_meta, "_LAZY_MIN_BYTES", 700)
    tensors = [_tensor_at(b"per_layer_token_embd.weight", [32, 32], 6, 0),
               _tensor_at(b"blk.0.attn_q.weight", [10, 10], 0, 704)]
    f = inspect_gguf(io.BytesIO(_gguf(_MTP_KVS, tensors))).spec_fields
    assert f["lazy_bytes"] == 704 and f["lazy_params"] == 1024


def test_a_ranged_read_of_an_unknown_table_type_charges_it_whole(monkeypatch):
    from rigma import gguf_meta
    monkeypatch.setattr(gguf_meta, "_LAZY_MIN_BYTES", 1)
    tensors = [_tensor_at(b"per_layer_token_embd.weight", [32, 32], 142, 0)]
    f = inspect_gguf(io.BytesIO(_gguf(_MTP_KVS, tensors))).spec_fields
    assert f["lazy_bytes"] == 0 and f["lazy_params"] == 0


def _kv_arr_i32(key, vals):
    T_I32 = 5
    body = b"".join(struct.pack("<i", v) for v in vals)
    return (_s(key) + struct.pack("<I", T_ARR)
            + struct.pack("<I", T_I32) + struct.pack("<Q", len(vals)) + body)


def _qwen4exp(ratios=True):
    """The KVs ggml-org's Qwen4-35B-A3B Q2_K part 1 carries for its geometry."""
    qsa = [(i + 1) % 4 == 0 for i in range(40)]
    kvs = [
        _kv_str(b"general.architecture", b"qwen4exp"),
        _kv_u32(b"qwen4exp.block_count", 40),
        _kv_u32(b"qwen4exp.context_length", 1048576),
        _kv_u32(b"qwen4exp.embedding_length", 2048),
        _kv_u32(b"qwen4exp.attention.head_count", 16),
        _kv_u32(b"qwen4exp.attention.head_count_kv", 2),
        _kv_u32(b"qwen4exp.attention.key_length", 256),
        _kv_u32(b"qwen4exp.full_attention_interval", 4),
        _kv_arr_bool(b"qwen4exp.attention.recurrent_layers", [not q for q in qsa]),
        _kv_u32(b"qwen4exp.ssm.state_size", 128),
        _kv_u32(b"qwen4exp.ssm.inner_size", 4096),
        _kv_u32(b"qwen4exp.ssm.conv_kernel", 4),
        _kv_u32(b"qwen4exp.ssm.group_count", 16),
        _kv_u32(b"qwen4exp.attention.indexer.head_count", 4),
        _kv_u32(b"qwen4exp.attention.indexer.key_length", 128),
    ]
    if ratios:
        kvs.append(_kv_arr_i32(b"qwen4exp.attention.compress_ratios",
                               [4 if q else 0 for q in qsa]))
    return kvs


def test_qwen4_reports_its_indexer_cache_width(tmp_path):
    """One K head of 128 per QSA layer, two rows (raw | pooled) when the layer
    pools keys: 10 * 128 * 2 = 2560 elements per token, half the main K."""
    f = inspect_gguf(_write(tmp_path, _qwen4exp())).spec_fields
    assert f["full_attn_layers"] == 10 and f["kv_geometry_unknown"] is False
    assert f["indexer_kv_width"] == 2560
    assert f["indexer_kv_width"] * 2 == f["full_attn_layers"] * f["kv_heads"] * f["head_dim"]


def test_qwen4_without_pooling_keeps_one_indexer_row(tmp_path):
    f = inspect_gguf(_write(tmp_path, _qwen4exp(ratios=False))).spec_fields
    assert f["indexer_kv_width"] == 1280


def test_other_archs_carry_no_indexer_cache(tmp_path):
    f = inspect_gguf(_write(tmp_path, _MTP_KVS)).spec_fields
    assert f["indexer_kv_width"] == 0
