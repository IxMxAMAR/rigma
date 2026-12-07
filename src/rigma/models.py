from __future__ import annotations

import re

from pydantic import BaseModel, Field, field_validator, model_validator

from . import spec_decode
from .gguf_meta import split_parts

STANDARD_GB = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]

# Bytes of KV cache per element, per side (K or V), for every cache type Rigma
# accepts. GGML block sizes: q4_0 18B/32, q4_1 20B/32, q5_0 22B/32, q5_1 24B/32,
# q8_0 34B/32, f16 and bf16 2B per element.
#
# ONE table, deliberately. The fit math (resolve.kv_bytes_per_token) sizes the
# cache from it and ComboFlags._symmetric_kv ranks precision with it; when those
# were two tables they disagreed, and a type the ranker did not list scored 0 and
# lost to q4_0 — the LEAST precise type — so a q5_1/q4_0 pair was silently
# rewritten to q4_0/q4_0. The validators below reject anything not in here, so a
# registry typo is a ValidationError where the spec is parsed rather than a
# KeyError from inside the arithmetic.
CACHE_BYTES = {
    "bf16": 2.0,
    "f16": 2.0,
    "q8_0": 1.0625,
    "q5_1": 0.75,
    "q5_0": 0.6875,
    "q4_1": 0.625,
    "q4_0": 0.5625,
}

# The `--parallel` value every launch uses, in ONE place: `RunPlan.server_args`
# writes it into the argv and `resolve` multiplies the hybrid recurrent-state
# buffer by it. Two literals would drift, and a fit that budgets one sequence
# while the engine allocates two is the silent overcommit this arithmetic exists
# to prevent. --kv-unified keeps the KV pool at ctx, so this multiplies only the
# recurrent state (llama_memory_recurrent sizes its buffer by n_seq_max), not the
# KV cache.
LAUNCH_PARALLEL = 2

# The engine's own defaults for the two batch sizes, in ONE place. `-b`/`-ub`
# are accepted and emitted by Rigma already (ComboFlags.batch/ubatch), but a
# launch default that leaves one of them unset still launches at these numbers,
# so the cross-check below has to compare against them rather than against 0.
# CONFIRMED at mainline b9867 common/common.h:
#     int32_t n_batch  = 2048; // logical batch size for prompt processing
#     int32_t n_ubatch =  512; // physical batch size for prompt processing
# (https://raw.githubusercontent.com/ggml-org/llama.cpp/b9867/common/common.h)
ENGINE_DEFAULT_BATCH = 2048
ENGINE_DEFAULT_UBATCH = 512

# The smallest context Rigma will LAUNCH, preflight, price or attribute to a
# model — the minimum usable window, in ONE place. It used to be a bare `2048`
# at four Python sites that all have to agree: the relaunch raise-to
# (`server_ops.perform_switch`), the `/api/server/ctx` preflight guard, the gguf
# probe's floor for a header that omits `context_length` (`hangar`), and the
# bottom rung of the `resolve.quant_verdicts` probe ladder. Raising the floor at
# one of them alone would desync the others: the guard would reject a ctx the
# raise-to would have accepted and silently bumped, and the Models page would
# keep pricing a window no launch produces.
#
# NOT the same quantity as `resolve.PLAN_CTX_FLOOR` (8192). That one is the
# smallest context the PLANNER will plan for — a model trained past it is
# planned at it, and a model with a smaller window is planned at its own. This
# one is the smallest context a launch will ask the engine for. The UI floors
# (`data/ui/panels.js` and `frontend-v2/src/models/LaunchDefaultsDialog.tsx`,
# both spelled `CTX_FLOOR`) are THIS floor, not the planning one. W5F5B-N3.
MIN_LAUNCH_CTX = 2048


def batch_pair_error(batch: int, ubatch: int) -> str:
    """Why this `-b`/`-ub` pair cannot launch, or "" when it can.

    The constraint is `n_ubatch <= n_batch` — the physical batch is a slice of
    the logical one. The engine does NOT refuse a violation: it silently CLAMPS
    the physical batch down to the logical one, so the `-ub` the user asked for
    never takes effect. Rigma therefore refuses the pair at write time — the
    SERVER answers 400 — rather than launching something other than what was
    asked for. An unset side is compared at the ENGINE default, not at 0:
    `batch` unset means 2048, so a stored `ubatch: 4096` is still illegal and
    must not be waved through.

    CONFIRMED at mainline b9867 src/llama-context.cpp:207 (fetched, not run):
        cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);
    (https://raw.githubusercontent.com/ggml-org/llama.cpp/b9867/src/llama-context.cpp)
    """
    if batch < 0 or ubatch < 0:
        return ("batch and ubatch must be 0 (no opinion) or a positive size")
    eff_b = batch or ENGINE_DEFAULT_BATCH
    eff_ub = ubatch or ENGINE_DEFAULT_UBATCH
    if eff_ub > eff_b:
        return (f"ubatch {eff_ub} exceeds batch {eff_b}: the server refuses a "
                "physical batch larger than the logical batch" +
                (" (batch is unset, so the default 2048 applies)"
                 if not batch else ""))
    return ""


def _valid_cache_type(v: str) -> str:
    if v not in CACHE_BYTES:
        raise ValueError(
            f"cache type must be one of {', '.join(sorted(CACHE_BYTES))}, "
            f"got {v!r}")
    return v


# --- the speculative-draft rules, in ONE place ------------------------------
#
# Both `ComboFlags` (a launch) and `LaunchDefaults` (a stored per-model default)
# carry these two values, and they must agree about what is legal — a default
# that ComboFlags would reject has to be rejected when it is STORED, not when
# the merge into ComboFlags goes through `model_copy` and skips validation.
# They live at module level rather than on one class so the other can call them
# as plain functions.

def _draft_artefact_shape(v: str) -> str:
    """SHAPE only — never existence. See `ComboFlags.spec_draft`."""
    return spec_decode.draft_shape(v)


def _conf_min_in_range(v: float) -> float:
    """A probability threshold in [0, 1]. See `ComboFlags.spec_conf_min`."""
    f = float(v)
    if f != f or f < 0 or f > 1:
        raise ValueError(f"a speculative probability threshold must be in "
                         f"[0, 1], got {v!r}")
    return f


# AUDIT 04-10: `NUL.gguf` is the NUL device, not a file — the download/delete
# sinks would "succeed" against the device and the model would never exist.
_RESERVED_DEVICE = re.compile(
    r"^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?$", re.I)


def ram_tier(mb: int) -> int:
    gb = mb / 1024
    return min(STANDARD_GB, key=lambda s: abs(s - gb))


class GpuInfo(BaseModel):
    vendor: str
    name: str
    vram_mb: int
    arch: str = "unknown"
    slug: str = "unknown"
    backends: list[str] = Field(default_factory=list)
    # R3-CAL-1: what a calibration needs to say WHICH card it was measured on.
    # `device_id` identifies the model, not the card, so it is not enough alone —
    # `device_uuid` is the per-card value. All three are optional because the CPU
    # backend has none and an old loader may not report a UUID.
    vendor_id: int | None = None
    device_id: int | None = None
    device_uuid: str = ""
    driver_version: int | str | None = None


class CpuInfo(BaseModel):
    cores: int
    name: str = ""


class HardwareProfile(BaseModel):
    gpus: list[GpuInfo]
    ram_mb: int
    ram_free_mb: int
    cpu: CpuInfo
    os: str  # "windows" | "linux" | "darwin"
    disk_free_gb: float
    # VRAM every process on the machine currently holds, measured. None when
    # unmeasurable. Windows overcommits VRAM rather than refusing, so planning
    # against a fixed "the desktop uses 1200MB" gets the difference silently
    # paged to system RAM (measured 2026-08-21: 4,107MB, 29% of the weights).
    vram_used_mb: float | None = None

    @property
    def primary_gpu(self) -> GpuInfo | None:
        return max(self.gpus, key=lambda g: g.vram_mb) if self.gpus else None

    @property
    def ram_tier_gb(self) -> int:
        return ram_tier(self.ram_mb)

    @property
    def fingerprint(self) -> str:
        gpu = self.primary_gpu
        head = f"{gpu.vendor}-{gpu.slug}" if gpu else "cpu-only"
        return f"{head}/ram-{self.ram_tier_gb}/{self.os}"


class MoESpec(BaseModel):
    total_b: float
    active_b: float
    expert_weight_fraction: float


class CachePolicy(BaseModel):
    k: str = "f16"
    v: str = "f16"
    reason: str = ""
    # True = use exactly these types, no q8_0 fallback. Set only by the Models
    # page explorer, where the whole point is to answer "what if the cache were
    # q4_0" — silently falling back to q8_0 made every choice show the same
    # answer. Never set on a stored spec; a real launch keeps the ladder so a
    # too-large f16 cache degrades instead of failing.
    pinned: bool = False

    @field_validator("k", "v")
    @classmethod
    def _known_cache_type(cls, v: str) -> str:
        return _valid_cache_type(v)


class GgufFile(BaseModel):
    repo: str
    file: str
    bytes: int
    quant: str
    sha256: str | None = None
    # Does THIS file carry the multi-token-prediction tensors? Per-file, not
    # per-model: whether a draft head survives is a decision the quantiser makes
    # per artefact, and asking llama.cpp for draft-mtp without them resets the
    # Vulkan driver rather than erroring. None = not probed yet.
    mtp: bool | None = None
    # WHICH speculative draft head this file carries — "mtp", "dflash",
    # "dflash2", "dspark", "dspark-prism", "eagle3", or None when the tensor
    # table does not say. Per FILE for the same reason `mtp` is: llama.cpp gives
    # the whole DFlash family one arch string and picks the variant from the
    # tensors, so only the artefact can answer. It is what lets a launch refuse
    # `--spec draft-dflash2` on a plain DFlash sidecar instead of loading it and
    # finding out (or resetting the Vulkan driver).
    draft_head: str | None = None
    # Bytes of this file the engine reads lazily from disk instead of loading:
    # Qwen4's `per_layer_token_embd.weight` n-gram table when it is over
    # llama.cpp's 4 GiB lazy threshold (see `gguf_meta._LAZY_TENSOR`). Neither
    # VRAM nor resident RAM, so the fit charges `bytes - lazy_bytes`. 0 = none
    # or not measured (a remote probe), which charges the whole file as before.
    lazy_bytes: int = 0
    # A split model's part sizes, part 1 first; empty for one file. `file` is part
    # 1 (what `-m` is given) and `bytes` the whole model, so everything keyed on
    # the name or charging the size is unchanged; the other parts' names follow
    # from `file` (see `files`).
    part_bytes: list[int] = Field(default_factory=list)

    @property
    def files(self) -> list[str]:
        """Every file this quant is, part 1 first."""
        return split_parts(self.file)

    @model_validator(mode="after")
    def _part_sizes_match_the_parts(self):
        if self.part_bytes and len(self.part_bytes) != len(self.files):
            raise ValueError(
                f"{self.file} names {len(self.files)} part(s) but "
                f"{len(self.part_bytes)} part size(s) were given")
        return self

    # AUDIT F57: docs/audit-2026-09-04-full.md
    #
    # `file` is joined onto `models_dir()` at every sink that WRITES or UNLINKS a
    # model file — `hangar.delete_file`, `delete_model`, `_download_file`,
    # `start_pull` — and nothing on that path checked where the join landed. A
    # registry entry carrying `..` would therefore write or delete outside the
    # models directory. The registry arrives over the network, so its contents are
    # not a constant of this program.
    #
    # `delete_file` does check the name belongs to the model, which is why this has
    # not been exploitable: the guard is only ever as good as the data it checks.
    #
    # Validated HERE, where every gguf name is parsed, so all four sinks are
    # covered by construction. A containment check at each sink would have to be
    # repeated and could be forgotten at the fifth; this cannot.
    #
    # A SUBDIRECTORY IS LEGITIMATE, and the obvious fix is wrong because of it.
    # `Q4_K_M/model.gguf` is a real quant in a real repo, stored under
    # `models_dir()/Q4_K_M/` — flattening to `Path(v).name` would silently
    # collide two quants of the same model into one file, and
    # `test_refresh_keeps_a_quant_that_lives_in_a_repo_subdirectory` is what
    # caught that. So this permits nesting and rejects only what can ESCAPE:
    #
    #   * an absolute path (leading separator, or the UNC form `//host/share`)
    #   * any `..` component, which is the actual escape
    #   * a colon, for the Windows drive-relative `D:x.gguf` — no separator, so it
    #     looks relative, but it resolves against another drive's directory
    #   * NUL, which truncates the name at the syscall boundary
    #
    # Both separators are split on. On POSIX a backslash is an ordinary filename
    # character, so a POSIX-only check would pass `..\..\x` and let it escape on
    # Windows — and CI runs Linux.
    @field_validator("file")
    @classmethod
    def _a_model_file_cannot_escape_the_models_directory(cls, v: str) -> str:
        if not v or "\x00" in v:
            raise ValueError(f"model file must be a non-empty name, got {v!r}")
        if ":" in v:
            raise ValueError(
                f"model file may not contain a drive or colon, got {v!r}: it is "
                "joined onto the models directory to be downloaded and deleted")
        parts = v.replace("\\", "/").split("/")
        if parts[0] == "" or ".." in parts:
            raise ValueError(
                f"model file must stay inside the models directory, got {v!r}: "
                "it is joined onto that directory to be downloaded and deleted")
        if any(_RESERVED_DEVICE.match(p.rstrip(" .")) for p in parts):
            raise ValueError(
                f"model file may not be a Windows reserved device name, got "
                f"{v!r}: it is joined onto the models directory to be "
                "downloaded and deleted")
        return v


class UseCase(BaseModel):
    name: str
    system_prompt: str
    description: str = ""


class LaunchDefaults(BaseModel):
    """How this model should be launched when nothing else says otherwise.

    Owner request 2026-08-19: "I have to change context then KV and model
    reloads 2 times to get me to my idle config." Applying them in one relaunch
    was fixed then; remembering them was not, so every plain load still landed
    wherever the resolver put it.

    It matters more than a preference. Measured on this machine 2026-08-21, the
    same model and quant ran at 9.95 tok/s in one configuration and 38.27 in
    another; the resolver cannot know which the user wants because the trade
    (context against speed against draft cache) is a judgement, not arithmetic.

    Unset means NO OPINION, and that is why every field has a falsy sentinel
    rather than a plausible-looking default: a model that only wants to pin its
    context must not thereby also pin its cache type.
    """
    # which gguf to prefer, by the label the Models page shows
    quant: str = ""
    ctx: int = 0
    kv: str = ""
    # tri-state: None keeps whatever the last launch used. Distinct from False,
    # which is an explicit "run this vision model text-only" — conflating them
    # would silently reload a projector the user turned off to free VRAM.
    vision: bool | None = None
    # speculative decoding, e.g. "draft-mtp". Only meaningful on a gguf that
    # actually carries the draft head; asking for it otherwise resets the
    # Vulkan driver rather than erroring.
    spec_type: str = ""
    spec_n_max: int = 0
    # The draft artefact and DSpark's confidence cut, storable per model for the
    # same reason spec_type is: a model that needs a DFlash2 sidecar needs it on
    # every launch, and re-typing the path is how a user ends up running DFlash
    # v1 while believing they asked for DFlash2. Validated HERE, unlike
    # `spec_type` was: a stored default is parsed from registry JSON or an HTTP
    # body, so a typo has to fail at parse time — the merge into ComboFlags goes
    # through `model_copy`, which does not re-run validators.
    spec_draft: str = ""
    spec_conf_min: float = 0.0
    # The draft's per-position PROBABILITY floor (`--spec-draft-p-min`), the
    # lever PR #25246 added for the DFlash family. Measured present in both
    # builds installed here (mainline b9867 and PrismML prism-b10743), unlike
    # `spec_conf_min`, whose flag those builds do not have.
    spec_p_min: float = 0.0

    @field_validator("spec_type")
    @classmethod
    def _launch_spec_known(cls, v: str) -> str:
        if v and v not in spec_decode.MODES:
            raise ValueError(f"spec_type must be one of {list(spec_decode.MODES)}")
        return v

    @field_validator("spec_draft")
    @classmethod
    def _launch_draft_shape(cls, v: str) -> str:
        # Same shape rule as ComboFlags; delegated rather than copied so the two
        # cannot drift into disagreeing about what "-md" vs "--spec-draft-hf"
        # means. Returns the VALUE, like its sibling above.
        _draft_artefact_shape(v)
        return v

    @field_validator("spec_conf_min", "spec_p_min")
    @classmethod
    def _launch_conf_range(cls, v: float) -> float:
        return _conf_min_in_range(v)
    # which compute backend to launch on, for a model that only runs on one.
    # Ternary-Bonsai-2's PQ2_0 weights need the prism fork's ROCm kernels; the
    # Vulkan backend loads them without complaint and then falls back to CPU
    # for every ternary tensor, which reads as a hang rather than an error.
    backend: str = ""
    # C10: the two batch sizes and the GPU-layer cap were Rigma-PRODUCIBLE
    # (`ComboFlags.batch`/`ubatch`/`ngl`, and the exhaustive sweep set
    # 16384/2048) but had no way in from the UI: a caller could not ask for
    # them, so the owner could not launch at a chosen batch/ubatch/ngl.
    #
    # 0 on either batch field = NO OPINION (the engine's 2048 / 512 stand).
    # `ubatch` is the one that costs memory: llama.cpp sizes its compute buffer
    # by the physical batch, so `resolve` charges it (see `compute_buffer_mb`).
    batch: int = 0
    ubatch: int = 0
    # A CAP on the resolver's own placement, not a pin: `resolve` and
    # `fit_for_launch` clamp it down to what actually fits at the chosen
    # ctx/cache and say so, because the alternative — putting more layers on
    # the GPU than the budget holds — is the silent paging the fit exists to
    # prevent. -1 = NO OPINION (the fit decides), NOT 0: `-ngl 0` is a real
    # request (every layer on the CPU), the same trap `ctx_checkpoints` avoids.
    ngl: int = -1

    @model_validator(mode="after")
    def _batch_pair_is_launchable(self) -> LaunchDefaults:
        why = batch_pair_error(self.batch, self.ubatch)
        if why:
            raise ValueError(why)
        return self

    def is_set(self, field: str) -> bool:
        """Whether this field carries an opinion. `vision` and `ngl` are the
        odd ones: their unset values are None and -1, not 0 or ""."""
        value = getattr(self, field)
        if field == "vision":
            return value is not None
        if field == "ngl":
            return value >= 0
        return bool(value)

    def as_overrides(self) -> dict:
        """Only the fields that were actually set, for merging over a request."""
        return {f: getattr(self, f) for f in
                ("quant", "ctx", "kv", "vision", "spec_type", "spec_n_max",
                 "spec_draft", "spec_conf_min", "spec_p_min",
                 "backend", "batch", "ubatch", "ngl")
                if self.is_set(f)}


class ModelSpec(BaseModel):
    slug: str
    family: str
    kind: str  # "dense" | "moe"
    n_layers: int
    full_attn_layers: int
    kv_heads: int
    head_dim: int
    native_ctx: int
    ggufs: list[GgufFile]
    moe: MoESpec | None = None
    cache_type_policy: CachePolicy = CachePolicy()
    license: str = ""
    use_cases: list[str] = Field(default_factory=list)
    capabilities: list[str] = Field(default_factory=list)  # tools|vision|thinking
    mmproj: GgufFile | None = None    # multimodal projector (vision models)
    sources: list[str] = Field(default_factory=list)
    custom: bool = False              # user-installed (Hangar), not registry
    # model-card recommended sampling (e.g. Qwen: temp .7 + DRY for quantized
    # builds). Weakest layer: session > preset > these.
    default_params: dict[str, float] = Field(default_factory=dict)
    # ---- probed facts (custom imports; registry specs are hand-authored) ----
    # Exact parameter count, summed from the tensor table's dims. Identical
    # across every quant of a model, so one probe prices them all: bits-per-
    # weight = bytes*8/params is then arithmetic on two measured quantities
    # rather than a guess from the filename.
    params: int = 0
    # Extra decoder blocks that exist only to draft tokens. NOT part of n_layers
    # — see gguf_meta for why block_count is the wrong number to store.
    mtp_layers: int = 0
    # Every Nth layer keeps a growing KV cache (Qwen3.5/3.8 hybrid attention).
    # Stored so a spec written by an older probe can be re-derived without the
    # multi-GB file being on disk.
    full_attention_interval: int = 0
    # AUDIT F19: docs/audit-2026-09-04-full.md — a sliding-window model keeps a
    # SECOND, window-sized KV cache for the layers `full_attn_layers` excludes.
    # Budgeting those layers as zero is ~400 MiB unaccounted on a 27B-class SWA
    # model, and it errs toward accepting a plan the card cannot hold — the one
    # approximation in the fit math that was unsafe in that direction. Defaults
    # of 0 mean "not a windowed model", which charges nothing.
    swa_layers: int = 0
    swa_kv_heads: int = 0
    swa_window: int = 0
    # Recurrent (Mamba/DeltaNet-style) layers and the geometry llama.cpp uses to
    # size their per-sequence RS buffer. `recurrent_layers` is how many of
    # `n_layers` hold a fixed recurrent state instead of a growing KV cache;
    # gguf_meta derives it from the attention pattern. The four ssm_* values are
    # the header's `ssm.*` keys. A model that declares recurrent layers without
    # them is charged 0 and MARKED UNKNOWN by the fit rather than read as dense.
    recurrent_layers: int = 0
    ssm_state_size: int = 0
    ssm_inner_size: int = 0
    ssm_conv_kernel: int = 0
    ssm_group_count: int = 0
    # A2d: positive evidence of recurrent state whose COUNT or SIZE the probe
    # could not derive — a pure-Mamba header, an explicit
    # `attention.recurrent_layers` array, or a partial `ssm.*` set. The fit
    # reports `rs=unknown` rather than charging a zero it cannot stand behind;
    # a confident wrong number is the failure mode.
    rs_geometry_unknown: bool = False
    # A2d-kv: positive evidence of a KV cache whose WIDTH or LAYER SPLIT the
    # probe could not derive — a missing `attention.head_count_kv`, a partial
    # sliding-window geometry, or a declared recurrent-layers array over a
    # scalar kv count. The fit reports `kv=unknown` rather than presenting a
    # confident zero (or estimate) as a measured number.
    kv_geometry_unknown: bool = False
    # K elements per token of a second, K-only cache in the -ctk type: Qwen4's
    # QSA indexer (gguf_meta). Charged with the main KV by kv_bytes_per_token.
    indexer_kv_width: int = 0
    # False = the gguf shipped no tokenizer.chat_template, so an empty
    # capability list is missing evidence rather than a finding about the model.
    has_template: bool = True
    # The configuration this model should come up in. None = no opinion, let
    # the resolver choose as before.
    launch: LaunchDefaults | None = None
    # Bumped when the probe learns to read something it used to get wrong;
    # specs below PROBE_VERSION are re-derived on read (hangar.heal_spec).
    probe_version: int = 0


# Injected right before the end-of-thinking tag when --reasoning-budget runs
# out. Written as an instruction the model can act on in a few tokens: state the
# decision, do not restart the analysis.
BUDGET_EXHAUSTED = (
    "You have used your thinking budget. Stop analysing now and write your "
    "answer. Begin it by stating, briefly, the decisions you reached and the "
    "single next step you are taking — anything you do not write down here is "
    "lost to the next turn."
)


# The `--reasoning-effort` levels the engine documents, verbatim from the flag's
# own help string (PrismML-Eng/llama.cpp 87268f77 common/arg.cpp:3678-3680):
# "'default' to keep the template default, or a level such as 'minimal', 'low',
# 'medium', 'high', 'xhigh' or 'max' (default: default)". The handler stores the
# string into `default_template_kwargs["reasoning_effort"]` with NO validation of
# its own, so this list is Rigma's guard against a silent typo, not an engine
# bound. `default` is the sentinel for "no opinion" and is never emitted.
REASONING_EFFORTS = ("default", "minimal", "low", "medium", "high", "xhigh", "max")


class ComboFlags(BaseModel):
    ctx: int
    ngl: int = 99
    n_cpu_moe: int = 0
    flash_attn: str = "on"   # on | off | auto (legacy bools coerced)
    cache_type_k: str = "f16"
    cache_type_v: str = "f16"
    reasoning: str = ""   # ""(engine default) | on | off | auto
    # Max thinking tokens per turn. Back to -1 (engine default, unlimited)
    # after a 16384 default coincided with decode collapsing from ~26 t/s to
    # 0.59 t/s on a fresh 4K-context chat (2026-08-28). It was the only launch
    # flag that changed, so it is the only one that gets reverted until it is
    # measured on its own. The runaway-deliberation problem it was meant to
    # solve is real, but it is worth less than 50x the speed.
    #
    # -1 HERE IS A REAL ENGINE VALUE, NOT A SENTINEL. mainline b9867
    # `--reasoning-budget` documents "token budget for thinking: -1 for
    # unrestricted, 0 for immediate end, N>0 for token budget (default: -1)"
    # and its handler rejects only `< -1` (common/arg.cpp:3287-3291; the default
    # is `reasoning_budget_tokens = -1` in common/common.h:284). Rigma's -1 and
    # the engine's default therefore COINCIDE, which is why `server_args` may
    # omit the flag for -1 and still mean "unrestricted". Do not read this -1 as
    # the same kind of thing as `ctx_checkpoints`'s -1 below: that one is
    # Rigma-only (the engine's own default is 32) and exists solely to mean
    # "omit". Same glyph, opposite provenance — hence the comment.
    reasoning_budget: int = -1
    # How thought tags come back on the OpenAI wire: ""(use the plan default
    # below) | none | auto | deepseek | deepseek-legacy. `deepseek` keeps
    # thinking OUT of `message.content` and in `message.reasoning_content`,
    # including in streaming deltas — the shape a DeepSeek-style client parses.
    reasoning_format: str = ""
    # The name an OpenAI-compatible client asks for. Empty = the plan's slug,
    # which is the name Rigma itself writes into its harness configs.
    alias: str = ""
    # Launch-level default for the chat template's `reasoning_effort` kwarg,
    # sent only to a build that has the flag (see `server_args`). ""
    # (and the engine's own "default") mean NO OPINION, so the flag is omitted
    # and the template keeps its default. Rigma still sends a per-request effort
    # for a session that names one (`serve.py`), and a request kwarg wins over
    # this server-side default, so the two cannot fight.
    reasoning_effort: str = ""
    spec_type: str = "none"   # one of spec_decode.MODES (the engine list, named)
    spec_n_max: int = 3
    # The DRAFT artefact for the modes whose head is a separate gguf (DFlash,
    # DFlash2, DSpark, EAGLE-3): a path to a .gguf, or a HuggingFace
    # `user/model[:quant]` id. Empty means "the user has not said", which is a
    # real answer — upstream can discover a sidecar from the target repo — but
    # for every mode in `spec_decode.NEEDS_DRAFT_FILE` Rigma will refuse the
    # launch rather than let the engine guess, because a mismatch there is a
    # Vulkan driver reset, not an error message.
    spec_draft: str = ""
    # DSpark's confidence truncation (`--spec-draft-conf-min P`): cut a drafted
    # block at the first position whose predicted acceptance falls below P.
    # 0.0 is the engine's own default (disabled), so it emits nothing.
    spec_conf_min: float = 0.0
    # The draft's own probability floor — see `ComboFlags.spec_p_min`.
    spec_p_min: float = 0.0
    batch: int = 0        # -b logical batch (0 = engine default 2048)
    ubatch: int = 0       # -ub physical batch (0 = engine default 512)
    # Max context checkpoints per slot. -1 = NO OPINION (flag omitted, engine
    # default 32 stands); 0 is a real value that disables checkpoints. See
    # server_args for what a checkpoint count does on a recurrent hybrid.
    ctx_checkpoints: int = -1
    env: dict[str, str] = Field(default_factory=dict)  # engine-spawn env overrides
    # C2: a SWEEP-TRIALLED lever, never a launch default. `--no-op-offload`
    # keeps llama.cpp's KV-cache KQ/KQV ops on the CPU instead of offloading
    # them to the device. Verified at BOTH pins:
    #   raw.githubusercontent.com/PrismML-Eng/llama.cpp/87268f77/common/arg.cpp
    #     L2929-2936: {"--op-offload"}, {"--no-op-offload"} — bool, `params.no_op_offload = !value`
    #   raw.githubusercontent.com/ggml-org/llama.cpp/b9867/common/arg.cpp
    #     L2639-2646: the same pair, identically
    # and the compiled default is op-offload ON at both pins:
    #   .../87268f77/common/common.h L572: `bool no_op_offload = false;`
    #   .../b9867/common/common.h    L581: `bool no_op_offload = false;`
    # so this is a pure off-switch: True emits `--no-op-offload`, False emits
    # NOTHING and every pre-existing argv stays byte-identical.
    #
    # WHY this lever is worth a trial on THIS card (RX 9070 XT, ROCm): it is the
    # same class of lever as the GGML_VK_* driver toggles the sweep already A/Bs
    # — a placement decision whose direction on RDNA4 is not knowable from first
    # principles, only by a measurement, which is what a sweep row is for.
    #
    # PREDICTION (§0.5), NOT a measurement: if one offloaded KV op costs ~20 us
    # of extra launch/sync overhead (UNVERIFIED assumed constant) and a 32-layer
    # model runs one such op per layer per decoded token, host-side placement
    # saves 32 * 20 us = 0.64 ms/token. Against the 36.8 t/s live figure already
    # recorded in bench.crowned_row's docstring (27.2 ms/token) that is
    # 27.2 -> 26.6 ms, about +2.4%.
    # Below ~2 us/op the win is under 0.25% and the row must lose to baseline.
    # The sweep decides; nothing here assumes it wins.
    no_op_offload: bool = False

    @field_validator("flash_attn", mode="before")
    @classmethod
    def _coerce_fa(cls, v):
        if isinstance(v, bool):
            return "on" if v else "off"
        if v not in ("on", "off", "auto"):
            raise ValueError("flash_attn must be on, off, or auto")
        return v

    @field_validator("alias")
    @classmethod
    def _alias_is_one_name(cls, v: str) -> str:
        # llama.cpp does NOT take `--alias` verbatim: it runs the value through
        # `string_split(value, ',')` (PrismML-Eng 87268f77 common/arg.cpp:2997,
        # ggml-org b9867 :2707) into a `std::set<std::string>`, and
        # `server-context.cpp` serves `*model_alias.begin()` — the
        # lexicographically FIRST element. So a hand-written alias containing a
        # comma silently becomes several names and the one the server answers
        # to may not be the one the user wrote. An auto-slug can never do this
        # (`hangar._slugify` strips every non-`[a-z0-9.]` character), so the
        # only way in is a hand-written alias, which is what this rejects.
        # Empty stays legal: "" means "use the plan's slug".
        # CONSTRUCTION-ONLY (B7E-n1): pydantic's `validate_assignment` is off for
        # this model, so `model_copy(update={"alias": ...})` and a plain
        # `flags.alias = ...` bypass this validator. That is safe today because
        # NOTHING sets `alias` after construction: `sweep_configs`/
        # `quick_configs` override keys are a fixed literal set (bench.py), and
        # the resolver, CLI, server_ops and bench never write it — the only
        # reader is `served_as = self.flags.alias or self.model_slug` below. Do
        # NOT turn on `validate_assignment` to close the gap: that would change
        # the validation behaviour of every model in this file for a bypass no
        # production caller can reach.
        if "," in v:
            raise ValueError(
                "alias must not contain a comma: llama.cpp splits --alias on "
                "commas into multiple names, and only the first is served")
        return v

    @field_validator("reasoning_format")
    @classmethod
    def _known_reasoning_format(cls, v: str) -> str:
        # The engine's own accepted spellings (common/arg.cpp, both pins:
        # `{"--reasoning-format"}, "FORMAT"` — none | deepseek |
        # deepseek-legacy, plus `auto` in the enum). Validated HERE so a combo
        # or a model default with a typo is a ValidationError at parse time
        # rather than an engine that refuses to launch.
        ok = {"", "none", "auto", "deepseek", "deepseek-legacy"}
        if v not in ok:
            raise ValueError(f"reasoning_format must be one of {sorted(ok)}")
        return v

    @field_validator("spec_type")
    @classmethod
    def _known_spec(cls, v):
        # The list lives in `spec_decode` because it is no longer only an engine
        # list: a mode has a per-engine translation and a required artefact, and
        # two copies of the vocabulary would drift. Every value that stored
        # specs, registry combos, launch defaults and calibration rows already
        # carry is still accepted (`spec_decode.LEGACY_MODES`).
        if v not in spec_decode.MODES:
            raise ValueError(f"spec_type must be one of {list(spec_decode.MODES)}")
        return v

    @field_validator("spec_draft")
    @classmethod
    def _draft_artefact_shape(cls, v: str) -> str:
        # SHAPE only — never existence. `rigma plan` must be able to describe a
        # launch whose draft file has not been downloaded yet, exactly as it does
        # for the model itself; the file is checked where it is actually needed
        # (at launch, in `hangar.resolve_draft_file`). What is rejected here is a
        # value that is NEITHER a gguf path NOR a `user/model` id, because that
        # can only be a typo, and the two shapes select two different engine
        # flags (`-md` vs `--spec-draft-hf`). The helper is called for its
        # verdict only: the VALUE is what gets stored, never the shape's name.
        _draft_artefact_shape(v)
        return v

    @field_validator("spec_conf_min", "spec_p_min")
    @classmethod
    def _conf_min_in_range(cls, v: float) -> float:
        # `--spec-draft-conf-min P` is a probability threshold. The engine's own
        # default is 0 (disabled); above 1 it can never accept a position, which
        # is a real (if pointless) request, but a negative or NaN threshold is
        # not a request at all.
        return _conf_min_in_range(v)

    @field_validator("cache_type_k", "cache_type_v")
    @classmethod
    def _known_cache_types(cls, v: str) -> str:
        return _valid_cache_type(v)

    @field_validator("ctx_checkpoints")
    @classmethod
    def _checkpoints_in_range(cls, v: int) -> int:
        # The engine itself checks nothing here: the fork and mainline handlers
        # both just assign `params.n_ctx_checkpoints = value` (common/arg.cpp
        # 87268f77:1690-1692, b9867:1452-1454), unlike the neighbouring
        # `--checkpoint-min-step`, which rejects negatives. So -1 is Rigma's own
        # "omit the flag" sentinel and everything below it is nonsense a
        # negative count would pass straight to the engine.
        if v < -1:
            raise ValueError(
                f"ctx_checkpoints must be -1 (engine default) or >= 0, got {v}")
        return v

    @field_validator("reasoning_effort")
    @classmethod
    def _known_reasoning_effort(cls, v: str) -> str:
        if v and v not in REASONING_EFFORTS:
            raise ValueError(
                f"reasoning_effort must be one of "
                f"{', '.join(REASONING_EFFORTS)}, got {v!r}")
        return v

    @model_validator(mode="after")
    def _batch_pair_is_launchable(self):
        # The argv carrier too, not just LaunchDefaults: `server_args` writes
        # `-b`/`-ub` straight from these fields, so a plan that reached here
        # with `ubatch > batch` (a hand-edited calibration row, a bench config)
        # must be refused where every other bad flag value already is. An unset
        # side is compared at the engine default (2048/512), same rule.
        why = batch_pair_error(self.batch, self.ubatch)
        if why:
            raise ValueError(why)
        return self

    @model_validator(mode="after")
    def _symmetric_kv(self):
        # K and V are kept symmetric. The old reason — "the fused flash-attn
        # kernel only fires when ctk==ctv" — is FALSE on Vulkan at 87268f77,
        # where supports_op checks K and V independently and rejects only a
        # BF16/non-BF16 mix, but TRUE on the CUDA/HIP path, where fattn.cu
        # without GGML_CUDA_FA_ALL_QUANTS selects no kernel for a mismatch (and
        # the shipped PrismML HIP build does not define it, nor accept
        # q4_1/q5_0/q5_1 even symmetric). Rigma runs both backends, and
        # `-fa on` degrades to CPU attention SILENTLY when a pair is
        # unsupported, so symmetric stays the safe common denominator.
        # Normalize both to the more-precise type so a half-specified pair
        # cannot silently degrade quality either.
        #
        # Precision IS CACHE_BYTES: bytes per element per side. The old local
        # rank table listed only f16/q8_0/q4_0 and defaulted every other type to
        # 0, so q5_1, q5_0, q4_1 and bf16 all lost to q4_0 — the least precise
        # type in the table — and an asymmetric pair was silently rewritten to
        # the worst one. Ties (bf16 vs f16) keep K, as before.
        if self.cache_type_k != self.cache_type_v:
            self.cache_type_k = self.cache_type_v = max(
                (self.cache_type_k, self.cache_type_v),
                key=lambda t: CACHE_BYTES[t])
        return self


class Budget(BaseModel):
    vram_mb: int
    ram_mb: int


class Combo(BaseModel):
    model: str
    quant: str
    backend: str
    flags: ComboFlags
    budget: Budget | None = None
    expected: dict | None = None
    verified: dict | None = None
    notes: str = ""
    sources: list[str] = Field(default_factory=list)


class RunPlan(BaseModel):
    model_slug: str
    gguf: GgufFile
    backend: str
    flags: ComboFlags
    origin: str  # "combo:<path>" | "class:<path>" | "calculator"
    explain: list[str] = Field(default_factory=list)
    # THE PLACEMENT RECEIPT, when the plan is a MoE. One line per budget term:
    # the card's claimable total and what is reserved out of it, the weight
    # split between card and host RAM, the KV charge and the expert slab with
    # its provenance. Separate from `explain` because `explain` is printed at
    # launch once per fit attempt and has to stay one line, while this is the
    # detail a `--explain` reader asked for. Empty for a dense model, where
    # there is no split to state.
    placement: list[str] = Field(default_factory=list)
    # THE FROZEN ENGINE CAPABILITIES: the long flags and `--spec-type` values
    # the binary chosen for this plan lists in its own `--help`, recorded when
    # it is chosen (`server_ops.engine_binary_for_plan`). None while no binary
    # has been chosen, or when it could not be asked. `server_args` reads ONLY
    # these and never re-asks at argv-build time, because the choice depends on
    # the model being on disk and `ensure_model` can put it there between the
    # choice and the argv — exactly how a first run once launched mainline b9867
    # with `--reasoning-effort`, which it exits on in argparse.
    #
    # None omits every flag a build may lack: a plan that never chose a binary (a
    # `--dry-run` preview, a unit test) sends none of them. `model_copy` carries
    # them, so calibration/sweep copies keep the decision.
    engine_flags: frozenset[str] | None = None
    engine_spec_types: frozenset[str] | None = None

    def server_args(self, model_path: str, port: int) -> list[str]:
        # --parallel 2 + --kv-unified: one slot for the user's conversation,
        # one for Rigma's own aux calls (auto-title, compaction, delegate,
        # memory harvest). With ONE slot every aux call evicted the main
        # trajectory's prompt cache, forcing a full re-prefill of 20-60K
        # tokens (~30-90s dead) before the next real turn — the single
        # biggest hidden latency tax on agent runs (audit 2026-07-21).
        # --kv-unified keeps ONE shared KV pool of size ctx, so the memory
        # the resolver budgeted is unchanged (non-unified would allocate a
        # full ctx PER SLOT — the 4x overflow the old --parallel 1 avoided).
        args = ["-m", model_path, "--port", str(port), "--host", "127.0.0.1",
                "-ngl", str(self.flags.ngl), "-c", str(self.flags.ctx),
                "--parallel", str(LAUNCH_PARALLEL), "--kv-unified"]
        # llama-server ids the model by its gguf PATH unless told otherwise, so
        # an OpenAI-compatible client configured with the slug (the name Rigma
        # itself writes into its harness configs) asks for a name the server
        # does not answer to. `--alias` adds the slug as a name it does. It is
        # additive — the path id stays — so nothing that already worked stops.
        # Flag verified at both pins: common/arg.cpp `{"-a", "--alias"},
        # "STRING"`, "set model name aliases, comma-separated (to be used by
        # API)".
        served_as = self.flags.alias or self.model_slug
        if served_as:
            args += ["--alias", served_as]
        if self.flags.n_cpu_moe > 0:
            args += ["--n-cpu-moe", str(self.flags.n_cpu_moe)]
        if self.flags.batch > 0:
            args += ["-b", str(self.flags.batch)]
        if self.flags.ubatch > 0:
            args += ["-ub", str(self.flags.ubatch)]
        args += ["-fa", self.flags.flash_attn]
        args += ["--cache-type-k", self.flags.cache_type_k,
                 "--cache-type-v", self.flags.cache_type_v]
        # C2: keep the KV KQ/KQV ops on the CPU. The default (False) emits
        # nothing, so no existing launch or argv changes; only a sweep that
        # trialled and crowned this axis turns it on. Flag spelling and the
        # op-offload-ON default verified at both pins — see
        # ComboFlags.no_op_offload for the URLs/lines and the PREDICTION.
        if self.flags.no_op_offload:
            args += ["--no-op-offload"]
        if self.flags.reasoning:
            args += ["--reasoning", self.flags.reasoning]
        if self.flags.reasoning_budget >= 0:
            args += ["--reasoning-budget", str(self.flags.reasoning_budget)]
            # What the model reads AS it is cut off. Without it the thinking
            # block is truncated mid-sentence and whatever it had worked out is
            # lost; with it, the budget ends in a conclusion instead of a
            # guillotine.
            args += ["--reasoning-budget-message", BUDGET_EXHAUSTED]
        # Pin the wire format for thought tags. Both pins' compiled default is
        # already DEEPSEEK (common/common.h: `reasoning_format =
        # COMMON_REASONING_FORMAT_DEEPSEEK`), so emitting it explicitly changes
        # nothing today — but the flag's own help text claims "auto" and
        # LLAMA_ARG_THINK can move it from the environment, so the contract a
        # DeepSeek-style client depends on is pinned rather than inherited.
        args += ["--reasoning-format", self.flags.reasoning_format or "deepseek"]
        # --reasoning-effort exists in the PrismML fork (87268f77) and in
        # mainline from before b13037, but not in b9867, which exits in argparse
        # on it before loading a weight. Sent only when the chosen binary's own
        # `--help` lists it (`engine_flags`).
        if (self.flags.reasoning_effort
                and self.flags.reasoning_effort != "default"
                and "--reasoning-effort" in (self.engine_flags or ())):
            args += ["--reasoning-effort", self.flags.reasoning_effort]
        if self.flags.spec_type and self.flags.spec_type != "none":
            # ONE translation, in `spec_decode`: Rigma's mode -> the engine's
            # --spec-type, plus the draft artefact flag (-md for a file,
            # --spec-draft-hf for a repo id) and DSpark's confidence cut. It
            # raises for a mode llama.cpp has no type for (P-EAGLE), which is
            # the honest failure: emitting an unknown --spec-type would be an
            # argparse exit after the user waited for a download.
            args += spec_decode.llamacpp_spec_args(
                self.flags.spec_type, n_max=self.flags.spec_n_max,
                draft=self.flags.spec_draft,
                conf_min=self.flags.spec_conf_min,
                p_min=self.flags.spec_p_min,
                engine_types=self.engine_spec_types)
        # reuse unchanged KV prefixes on edit/regenerate/compact turns.
        # (No effect on DeltaNet hybrids — KV shifting is unsupported there,
        # llama.cpp #18497 — but harmless, and it still helps pure
        # transformers.)
        args += ["--cache-reuse", "256"]
        # hybrid/recurrent models can't rewind KV freely: any edit deep in
        # history rolls back to the nearest checkpoint or reprocesses from
        # scratch. Denser checkpoints (default spacing 8192) make observation
        # masking and compaction edits cheap; harmless on pure transformers.
        #
        # `--checkpoint-min-step`/`-cms` sets the SPACING between checkpoints
        # (PrismML 87268f77 common/arg.cpp:1695, mainline b9867:1457). The COUNT
        # is a separate flag, `-ctxcp`/`--ctx-checkpoints` (same file,
        # 87268f77:1687 / b9867:1449), default 32 per slot (common/common.h
        # 87268f77:619 / b9867:623). The count is what bounds how far back a
        # recurrent hybrid can rewind without reprocessing: every extra
        # checkpoint is another point the DeltaNet state can be restored to,
        # traded against the memory the checkpoints hold. -1 leaves it alone, so
        # a plan that does not ask for the lever is byte-identical to before.
        if self.flags.ctx_checkpoints >= 0:
            args += ["--ctx-checkpoints", str(self.flags.ctx_checkpoints)]
        args += ["--checkpoint-min-step", "4096"]
        # The load accounting `engine_log` reads (`offloaded N/M`, the buffer
        # sizes, the split count) is printed at verbosity 4. b13037 and the
        # Prism fork default to 3, so a launch without this left the Engine
        # panel's findings empty. Measured on b13037: about 25 log lines per
        # request at 4, none of them carrying prompt text.
        args += ["-lv", "4"]
        return args
