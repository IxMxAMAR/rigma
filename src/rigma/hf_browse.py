"""Browse Hugging Face for gguf models and fit-check them BEFORE download.

The trick: HF serves ranged reads, so the first few MB of any remote gguf
give us the same header gguf_meta parses locally — layers, KV geometry,
context, template capabilities. That feeds the real fit calculator, so every
quant in a repo gets an honest "fits at ~N ctx / too big" verdict costing
megabytes, not a 20 GB download.
"""
from __future__ import annotations

import io
import os
import re

import httpx

from .gguf_meta import GgufParseError, inspect_gguf, read_tensor_index, split_parts
from .hangar import (HangarError, _distinct_quants, _quant_from_name,
                     _reject_case_twins, _write_spec, model_slug)
from .models import GgufFile, ModelSpec

HF = "https://huggingface.co"
_RANGE_STEPS_MB = (8, 32, 64)   # escalate when a huge vocab pads the header
# auxiliary ggufs that are NOT standalone runnable models: importance-matrix
# data and speculative-decoding draft heads (MTP/EAGLE/Medusa). Left in the
# quant list they show up as tiny phantom "models" and, being the smallest
# file, get picked as the header-probe source — mislabelling the real model
# (live repro 2026-07-18: a 240MB mtp-*.gguf made a 26B MoE read as "dense").
_AUX_MARKERS = ("imatrix", "eagle", "medusa")
# Matched as whole tokens, never as substrings: "eagle" is inside ordinary
# words ("Beagle") and directory names, so `m in n` hid any quant whose path
# merely contained it. `-draft` keeps its substring form — the leading hyphen
# is already a token boundary — and the MTP test below anchors the same way.
_AUX_TOKEN_SPLIT = re.compile(r"[-_./]+")
# "mtp" as a bare substring was wrong: MTP-PRESERVED models carry it in their
# name ("...-Native-MTP-Preserved-APEX-I-Compact.gguf", unsloth's
# "...-A3B-MTP-UD-Q4_K_XL.gguf") and are exactly what the user wants. Only a
# standalone draft head — mtp.gguf / foo-mtp.gguf / foo-mtp-head.gguf — is aux.
# A head is named like an mmproj — "mtp-<model>.gguf" (prefix) — or ends in
# "-mtp.gguf"/"-mtp-head.gguf". "mtp" in the MIDDLE is a descriptor of a full
# model ("...-MTP-Preserved-I-Compact.gguf") and must NOT be filtered.
_AUX_MTP_RE = re.compile(
    r"(?:^|/)mtp[-_][^/]*\.gguf$"          # mtp-gemma-4-26B-A4B-it.gguf
    r"|(?:^|[-_/])mtp(?:[-_]?head)?\.gguf$",  # foo-mtp.gguf, mtp-head.gguf
    re.I)


# A standalone draft head is TINY beside the models it drafts for: the Gemma
# case this filter was written for was a 240MB head next to a 26GB model, 0.9%
# of it. A full model that happens to carry the head is the same order of size
# as its plain sibling — 0bserverx ships RVN-IQ3_M.gguf at 12.6GB and
# RVN-IQ3_M-mtp.gguf at 13.0GB, the head adding 0.4GB (owner, 2026-08-19).
# Name alone cannot tell those apart, and guessing wrong hid 26 of that repo's
# 53 files, including a 50.5GB BF16 — the MTP builds being exactly the ones that
# make speculative decoding possible.
_AUX_MTP_MAX_SHARE = 0.10


def _is_aux_gguf(name: str) -> bool:
    """Name-only markers: importance-matrix data and non-MTP draft heads.

    Whole tokens, not substrings (07-7): `eagle` inside `Beagle-9B-Q4_K_M.gguf`
    used to read as an EAGLE draft head and drop a real quant from the list."""
    n = name.lower()
    if "-draft" in n:
        return True
    return any(t in _AUX_MARKERS for t in _AUX_TOKEN_SPLIT.split(n))


def _is_aux_mtp(name: str, size: int, biggest: int) -> bool:
    """An MTP-named file that is small enough to be a draft head rather than a
    model. Size decides; the name only selects candidates."""
    if not _AUX_MTP_RE.search(name.lower()):
        return False
    if not biggest or not size:
        return True          # no size to judge by: keep the old, safe answer
    return size < _AUX_MTP_MAX_SHARE * biggest


def _headers() -> dict:
    tok = os.environ.get("HF_TOKEN", "")
    return {"authorization": f"Bearer {tok}"} if tok else {}


def _get_json(path: str, params: dict | None = None):
    try:
        r = httpx.get(HF + path, params=params, headers=_headers(),
                      timeout=20, follow_redirects=True)
    except httpx.HTTPError as e:
        raise HangarError(f"Hugging Face unreachable: {e}") from e
    if r.status_code in (401, 403):
        raise HangarError("that repo is gated — accept its license on "
                          "huggingface.co and set HF_TOKEN")
    if r.status_code == 404:
        raise HangarError("not found on Hugging Face")
    if r.status_code >= 400:   # 429 rate-limit, 5xx hiccups — stay friendly
        raise HangarError(f"Hugging Face replied HTTP {r.status_code} — "
                          "try again in a moment")
    return r.json()


def _fetch_head(repo: str, file: str, cap_mb: int) -> bytes:
    """First cap_mb MB of a repo file (Range survives the CDN redirect).

    Streams and hard-caps the read: if a mirror ignores the Range header and
    replies 200 with the whole 40GB file, we must not pull it into memory."""
    cap = cap_mb * 2**20
    try:
        with httpx.stream("GET", f"{HF}/{repo}/resolve/main/{file}",
                          headers={**_headers(),
                                   "range": f"bytes=0-{cap - 1}"},
                          timeout=90, follow_redirects=True) as r:
            if r.status_code in (401, 403):
                raise HangarError("that repo is gated — accept its license on "
                                  "huggingface.co and set HF_TOKEN")
            if r.status_code not in (200, 206):
                raise HangarError(f"couldn't read {file} "
                                  f"(HTTP {r.status_code})")
            buf = bytearray()
            for chunk in r.iter_bytes(1 << 20):
                buf += chunk
                if len(buf) >= cap:     # server ignored Range — stop reading
                    break
            return bytes(buf[:cap])
    except HangarError:
        raise
    except httpx.HTTPError as e:
        raise HangarError(f"Hugging Face unreachable: {e}") from e


def search(query: str, limit: int = 12) -> list[dict]:
    rows = _get_json("/api/models", {"filter": "gguf", "search": query,
                                     "sort": "downloads", "direction": -1,
                                     "limit": limit})
    return [{"repo": m.get("id", ""), "downloads": m.get("downloads", 0),
             "likes": m.get("likes", 0),
             "updated": str(m.get("lastModified", ""))[:10]}
            for m in rows if m.get("id")]


def repo_files(repo: str) -> dict:
    # recursive: many repos nest quants in subdirs (a non-recursive tree
    # returns 0 ggufs and a misleading "no gguf in that repo")
    tree = _get_json(f"/api/models/{repo}/tree/main",
                     {"recursive": "true"})
    ggufs, mmprojs, split = [], [], 0
    sizes = {str(f.get("path", "")): int(f.get("size", 0) or 0) for f in tree
             if str(f.get("path", "")).lower().endswith(".gguf")}
    # A split model is one candidate under its part 1's name, sized as a whole,
    # and only when every part is there: llama.cpp refuses a missing one.
    cand, parts = [], {}
    for p, sz in sizes.items():
        names = split_parts(p)
        if len(names) == 1:
            cand.append((p, sz))
            continue
        if p != names[0]:
            continue
        if all(n in sizes for n in names):
            parts[p] = [sizes[n] for n in names]
            cand.append((p, sum(parts[p])))
        else:
            split += sum(n in sizes for n in names)
    # the MTP test is relative, so the yardstick has to be measured first
    biggest = max((sz for _, sz in cand), default=0)
    for p, sz in cand:
        if _is_aux_gguf(p):            # imatrix / draft / eagle / medusa
            continue
        if _is_aux_mtp(p, sz, biggest):   # a genuine standalone draft head
            continue
        entry = {"file": p, "bytes": sz}
        if p in parts:
            entry["part_bytes"] = parts[p]
        (mmprojs if "mmproj" in p.lower() else ggufs).append(entry)
    ggufs.sort(key=lambda g: -g["bytes"])    # registry order: largest first
    mm = None
    if mmprojs:   # f16 is the usual quality/size sweet spot; else biggest
        mm = next((m for m in mmprojs if "f16" in m["file"].lower()),
                  max(mmprojs, key=lambda m: m["bytes"]))
    return {"ggufs": ggufs, "mmproj": mm, "split_skipped": split}


def remote_inspect(repo: str, file: str):
    """gguf_meta over a ranged read; escalates if the header is padded out
    by a giant vocab array.

    Escalates for a cut-off TENSOR TABLE too, not just unreadable KVs. The
    table is what proves whether a draft head is really in the file, and it sits
    after the vocab: unsloth's Qwen3.8-27B parses fine at 8MB but its 866-tensor
    table only completes at 32MB. Stopping at the first successful KV parse
    would have reported "no MTP" for a file that has it — an absence that was
    never observed.

    A split model's other parts are read too, for their tensor tables: part 1
    holds every KV but only its share of the tensors (see gguf_meta._fold_parts).
    """
    parts = [io.BytesIO(_part_head(repo, name)) for name in split_parts(file)[1:]]
    last = None
    for cap in _RANGE_STEPS_MB:
        blob = _fetch_head(repo, file, cap)
        for part in parts:
            part.seek(0)
        try:
            info = inspect_gguf(io.BytesIO(blob), fallback_name=file, parts=parts)
        except GgufParseError as e:
            if "truncated" in str(e) and cap != _RANGE_STEPS_MB[-1] \
                    and len(blob) >= cap * 2**20:
                continue   # header really is bigger than this range
            raise HangarError(f"couldn't parse {file}: {e}") from e
        last = info
        if not info.tensors_truncated or cap == _RANGE_STEPS_MB[-1] \
                or len(blob) < cap * 2**20:
            return info
    if last is None:
        raise HangarError(f"couldn't read {file}")
    return last


def _part_head(repo: str, file: str) -> bytes:
    """A later split part's header. It carries only the `split.*` KVs and its own
    tensors, so it is small; read more only when the table was cut short."""
    for cap in (1,) + _RANGE_STEPS_MB:
        blob = _fetch_head(repo, file, cap)
        try:
            if not read_tensor_index(io.BytesIO(blob), parts=()).truncated:
                return blob
        except GgufParseError:
            pass
        if len(blob) < cap * 2**20:
            return blob
    return blob


def _spec_from_repo(repo: str) -> tuple[ModelSpec, dict]:
    rf = repo_files(repo)
    if not rf["ggufs"]:
        extra = (f" ({rf['split_skipped']} part(s) of split ggufs whose other "
                 "parts are missing were skipped)"
                 if rf["split_skipped"] else "")
        raise HangarError(f"no usable gguf in that repo{extra}")
    # AUDIT 07-3: two names differing only in case are one file on Windows.
    # Refuse the repo rather than build a spec whose rows share a file.
    names = [g["file"] for g in rf["ggufs"]]
    if rf.get("mmproj"):
        names.append(rf["mmproj"]["file"])
    _reject_case_twins(names)
    # probe cheapest header first; skip odd non-model ggufs (live find
    # 2026-07-17: bartowski repos ship imatrix data as .gguf) and fall
    # forward to the next smallest before giving up
    info, probed, last_err = None, "", None
    for probe in sorted(rf["ggufs"], key=lambda g: g["bytes"])[:3]:
        # The fall-forward has to cover a candidate that cannot be READ, not
        # just one that parses without metadata: a stray text file with a
        # .gguf extension, a 0-byte LFS pointer or a >64MB header used to
        # raise straight out of this loop and fail the whole repo, although
        # every real quant in it parses fine. Keep the last error so a repo
        # with nothing usable still says what was wrong.
        try:
            cand = remote_inspect(repo, probe["file"])
        except (HangarError, OSError, ValueError) as e:
            last_err = e
            continue
        f = cand.spec_fields
        if not cand.is_mmproj and f["n_layers"] > 0 and f["kv_heads"] > 0 \
                and f["head_dim"] > 0:
            info, probed = cand, probe["file"]
            break
    if info is None:
        detail = f" (last error: {last_err})" if last_err is not None else ""
        raise HangarError("no gguf in that repo carries usable model "
                          f"metadata — Rigma can't compute memory fit{detail}")
    f = info.spec_fields
    caps = sorted(set(info.capabilities)
                  | ({"vision"} if rf["mmproj"] else set()))
    from .hangar import moe_from_probe, spec_fields_from_probe
    moe = moe_from_probe(f, rf["ggufs"][0]["bytes"])
    mm = None
    if rf["mmproj"]:
        mm = GgufFile(repo=repo, file=rf["mmproj"]["file"],
                      bytes=rf["mmproj"]["bytes"],
                      quant=_quant_from_name(rf["mmproj"]["file"]))
    # MTP was verified on the file we probed; the others in the repo are
    # unknown until they are read. Claiming the probe's answer for all of them
    # is the per-model-claim-about-a-per-file-property bug this fixes.
    spec = ModelSpec(
        slug=model_slug(info.name, repo.rsplit("/", 1)[-1]),
        family=info.arch or "custom",
        kind=f["kind"],
        ggufs=[GgufFile(repo=repo, file=g["file"], bytes=g["bytes"], quant=q,
                        part_bytes=g.get("part_bytes", []),
                        mtp=f.get("mtp") if g["file"] == probed else None,
                        draft_head=(f.get("draft_head")
                                    if g["file"] == probed else None),
                        lazy_bytes=(f.get("lazy_bytes", 0)
                                    if g["file"] == probed else 0))
               for g, q in zip(rf["ggufs"],
                               _distinct_quants([g["file"]
                                                 for g in rf["ggufs"]]))],
        moe=moe, mmproj=mm, license="see model card", use_cases=["general"],
        capabilities=caps, custom=True,
        sources=[f"{HF}/{repo}"],
        **spec_fields_from_probe(f))
    from .hangar import inherit_family_defaults
    return inherit_family_defaults(spec, f), rf


def inspect_repo(repo: str, registry=None, profile=None, *, kv: str = "",
                 vision: bool = True, grow: str = "speed") -> dict:
    """Everything the browser UI needs: header-derived facts + a fit verdict
    per quant against THIS machine, before any download.

    kv/vision/grow are the Models page explorer's knobs, threaded through so the
    table you see BEFORE adding a repo is the same table you get after — a
    pre-download view that disagreed with the post-add one would be worse than
    no preview at all.
    """
    from .probe import probe_hardware
    from .quant_quality import (label_overstates, measured_bpw, quality_of,
                                total_loss)
    from .registry import Registry
    from .resolve import quant_verdicts, recommended_quant
    spec, rf = _spec_from_repo(repo)
    reg = registry if registry is not None else Registry.load()
    prof = profile if profile is not None else probe_hardware(reg.gpus)
    # running this model means SWITCHING to it (the current one unloads first),
    # so credit the loaded model's RAM back — otherwise a model that would fit
    # reads "too big" purely because the running engine is eating RAM
    if profile is None:
        from . import state as st
        from .server_ops import _free_current
        prof = _free_current(prof, st.read_state() or {}, reg)
    verdicts = quant_verdicts(spec, prof, kv=kv, vision=vision, grow=grow)
    quants = []
    # same grid the library card groups on, so one component renders both
    from .hangar import quant_variants
    axes = quant_variants([g.file for g in spec.ggufs])
    for g, (base, variants), v in zip(spec.ggufs, axes, verdicts):
        k = v.get("kv") or spec.cache_type_policy.k
        quants.append({"file": g.file, "quant": g.quant, "bytes": g.bytes,
                       "fit": v, "quality": quality_of(g.quant),
                       "total": total_loss(g.quant, k),
                       "mtp": g.mtp,
                       "draft_head": g.draft_head,
                       "bpw": measured_bpw(g.bytes, spec.params),
                       "label_drift": label_overstates(g.quant, g.bytes,
                                                       spec.params),
                       # a pre-add row can't be on disk; keeps the shape
                       # identical to /api/models so one component renders both
                       "base": base, "variants": variants,
                       "on_disk": False, "pullable": True})
    return {"repo": repo, "name": spec.slug, "family": spec.family,
            "kind": spec.kind, "native_ctx": spec.native_ctx,
            "capabilities": spec.capabilities,
            "already": spec.slug in reg.models,
            "params": spec.params, "n_layers": spec.n_layers,
            "full_attn_layers": spec.full_attn_layers,
            "mtp_layers": spec.mtp_layers, "has_template": spec.has_template,
            "mmproj": rf["mmproj"], "split_skipped": rf["split_skipped"],
            "ggufs": quants, "recommended": recommended_quant(quants)}


def add_model(repo: str, registry=None) -> ModelSpec:
    """Register the repo as a library model (no download yet — quants pull
    on demand through the normal Models-tab buttons)."""
    from .registry import Registry
    spec, _ = _spec_from_repo(repo)
    reg = registry if registry is not None else Registry.load()
    if spec.slug in reg.models:
        raise HangarError(_already_msg(repo, spec.slug, reg.models[spec.slug]))
    _write_spec(spec)
    return spec


def _already_msg(repo: str, slug: str, existing) -> str:
    """Why a repo you have never added can be refused under a name you have
    never seen.

    A model is keyed by the `general.name` INSIDE its gguf, not by the repo it
    came from — which is what makes two mirrors of one model dedupe instead of
    filling the library with copies. The cost is that the slug can look
    unrelated to what you typed: 0bserverx/Qwen3.8-27B-Heretic-Abliterated-
    Uncensored-GGUF calls itself "Qwen38 Ara v5" internally, so it lands at
    qwen38-ara-v5 and the old message named only that (owner, 2026-07-30).
    """
    srcs = [s.rsplit("/", 2)[-2] + "/" + s.rsplit("/", 1)[-1]
            if s.startswith("http") else s
            for s in (getattr(existing, "sources", None) or [])]
    from_repo = next((g.repo for g in (getattr(existing, "ggufs", None) or [])
                      if g.repo and g.repo != "local"), "")
    known = srcs[0] if srcs else from_repo
    if known and known.rstrip("/").lower().endswith(repo.lower()):
        return (f"you have already added that repo — it is in your library as "
                f"'{slug}'")
    where = f" (added from {known})" if known else ""
    return (f"'{slug}' is already in your library{where}, and this repo "
            f"contains the same model. Rigma names a model by the "
            f"`general.name` written inside its gguf — here that is "
            f"'{getattr(existing, 'family', '') or slug}' — so two uploads of "
            f"one model share a name instead of becoming duplicates. Remove "
            f"'{slug}' first if you want this upload instead.")
