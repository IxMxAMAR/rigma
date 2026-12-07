"""Can this engine load this model? Ask the file, before launching (R3-ENG-2).

The failure this exists for:

    gguf_init_from_reader: tensor 'output.weight' has invalid ggml type 142.
                           should be in [0, 42)

Rigma planned `ternary-bonsai-2-27b`, downloaded it, launched the pinned engine, and
got that — an error naming an internal enum value, with no statement of what is
wrong or what to do. The fact needed to predict it was **in the file's own tensor
table the whole time**: `read_tensor_index` already walked every tensor and already
read the ggml type id (it sits between the dims and the offset, so it cannot be
skipped), and simply discarded it. Capturing it costs no extra I/O.

So a model/engine incompatibility is now detectable **without launching anything and
without downloading an engine**, from a few hundred KB of header.

WHY THIS IS NOT "JUST CHECK THE VERSION"
`GGML_TYPE_PQ2_0 = 142` is private to a third-party llama.cpp fork
(PrismML-Eng/llama.cpp, branch `prism`). Mainline's enum stops at
`GGML_TYPE_Q2_0 = 42` with `GGML_TYPE_COUNT = 43`. Type ids above the mainline range
are not "newer mainline" — they are somebody else's numbering, and no mainline build
however new will accept them. The checker therefore reports a type id it does not
recognise as a *fork or future* signal rather than guessing a minimum build.

Numbers verified against `ggml/include/ggml.h` on mainline `master` and on the
fork's `prism` branch.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# ggml type ids, from mainline `ggml/include/ggml.h` (master). Deprecated and
# never-released numbers are included where they still appear in the wild, because a
# file using one is a real file someone will try to load.
KNOWN_TYPES: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1",
    6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
    16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
    21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32",
    27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16",
    34: "TQ1_0", 35: "TQ2_0",
    39: "MXFP4", 40: "NVFP4",
    41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3",
}

# The highest id mainline has ever defined, and its COUNT. A file using an id above
# `MAINLINE_MAX_TYPE` cannot be loaded by ANY mainline build, which is a different
# and more actionable statement than "your build is old".
MAINLINE_MAX_TYPE = 43
MAINLINE_TYPE_COUNT = 44

# The mainline table every fork Rigma has measured carries: through Q2_0 = 42.
# `engine-register --types scan` assumes this much for a fork; a type mainline
# appended later (F8_E4M3 = 43) is recorded only when the reference file has it.
FORK_BASELINE_COUNT = 43

# Type ids known to come from a specific fork, so the message can name the project
# instead of saying "unknown". Each entry: (owner/repo, what it adds, why).
FORK_TYPES: dict[int, tuple[str, str, str]] = {
    142: ("PrismML-Eng/llama.cpp", "PQ2_0",
          "private ternary quant; also needs the fork's runtime Walsh-Hadamard "
          "activation transform, which is a behaviour difference no version "
          "number expresses"),
    143: ("PrismML-Eng/llama.cpp", "PTQ1_0",
          "private ternary quant, group 128; same fork and same transform"),
    144: ("PrismML-Eng/llama.cpp", "PQ1_0",
          "private Q1_0 codec at group 64; same fork"),
    145: ("PrismML-Eng/llama.cpp", "PQ2_0M",
          "private min/max Q2_0 for the KV cache only; same fork"),
}


def engine_is_prism_fork(engine) -> bool:
    """Whether a REGISTERED engine build is the PrismML fork.

    THE ONE PLACE that answers "is this the fork?". `server_ops` freezes this
    answer onto the plan at the moment it chooses the binary
    (`server_ops.engine_binary_for_plan`), and `RunPlan.server_args` consumes the
    frozen value rather than re-asking at argv-build time. That matters because
    the two moments are not interchangeable: `_registered_engine_for` needs the
    model on disk, so a re-ask AFTER `ensure_model` can name a different build
    than the one already chosen. Freezing makes the binary and the fork-only flags
    come from the same decision.

    The answer is read from the build's OWN declared type table — the same fact
    `engine_registry.select` used to choose it — so it cannot drift from the
    binary. `engine` is an `engine_registry.CustomEngine`, or None for the pinned
    build; the pin is mainline b9867 and is never the fork. Unknown is not a fork:
    anything unprovable here must omit the fork-only flags, because their absence
    costs nothing on the fork while their presence kills a mainline launch in
    argparse before a weight is read.

    KNOWN LIMITATION — VERSION BLINDNESS. A PrismML build OLDER than 87268f77
    declares the same private types but predates `--reasoning-effort`, which was
    added at that commit. Registration carries a free-text `source` string and no
    version or commit (`engine_registry.CustomEngine`), so the age cannot be
    checked here: there is no ordered version to compare and no way to read the
    flag list without starting the engine. Such a build is therefore a FALSE
    POSITIVE. `runtime.launch_server` keeps that from being fatal — an engine
    that exits on the unknown argument is relaunched once without it (see
    `runtime._engine_rejected_flag`) — so the cost is a lost lever and one extra
    spawn, not a dead launch.

    Never raises: any failure to answer means "not the fork".
    """
    if engine is None:
        return False
    try:
        if not getattr(engine, "types_known", False):
            return False
        return any(int(t) in FORK_TYPES for t in (engine.types or []))
    except Exception:
        return False


@dataclass
class Compatibility:
    """Whether an engine can load a model, and why not if it cannot."""
    ok: bool = True
    unknown_types: list[int] = field(default_factory=list)
    fork_types: dict[int, str] = field(default_factory=dict)
    reason: str = ""
    advice: str = ""

    @property
    def blocked(self) -> bool:
        return not self.ok

    def as_dict(self) -> dict:
        return {"ok": self.ok, "unknown_types": self.unknown_types,
                "fork_types": self.fork_types, "reason": self.reason,
                "advice": self.advice}


def type_name(tid: int) -> str:
    """The enum name for a type id, or a labelled 'unknown'."""
    if tid in KNOWN_TYPES:
        return KNOWN_TYPES[tid]
    if tid in FORK_TYPES:
        return FORK_TYPES[tid][1]
    return f"type {tid}"


def check_types(type_counts: dict | None, *,
                complete: bool = True,
                engine_type_count: int | None = None) -> Compatibility:
    """Judge a tensor-type histogram against an engine's type table.

    `engine_type_count` is the engine's own `GGML_TYPE_COUNT` — the `N` from its
    `should be in [0, N)` error. **This matters and is not cosmetic.** An engine
    rejects any type id `>= N`, so `N` is the authoritative bound for THAT build:

      * b9867 reports `[0, 42)`  -> accepts 0..41, rejects Q2_0 = 42
      * the pinned b13037 reports `[0, 44)` -> accepts 0..43 (F8_E4M3 = 43)
      * the PrismML fork reports `[0, 144)`, or `[0, 146)` from prism-b12303

    A single module-level bound describes only one of those. Using master's 42 as
    the bound for b9867 produces a FALSE NEGATIVE: a Q2_0 file passes the check and
    then dies on the pinned engine with `invalid ggml type 42. should be in [0, 42)`.
    `KNOWN_TYPES` therefore says what each id MEANS, and the engine's own count says
    whether that build HAS it. Defaulting to mainline's current count keeps the
    no-engine-context case useful without pretending to be build-specific.

    `complete=False` (a truncated ranged read) returns ok=True with a caveat rather
    than a verdict: a partial histogram cannot show that a file is loadable, and
    reporting a false incompatibility would be worse than reporting none. Presence of
    a bad type is always trustworthy; absence from a partial read is not.
    """
    if not type_counts:
        return Compatibility(ok=True, reason="no tensor types were read")

    # A partial histogram is not a verdict, and this must return BEFORE any bound
    # logic: a truncated read cannot show that a file is loadable, but it also must
    # not manufacture an incompatibility from the types it happened to see.
    if not complete:
        return Compatibility(
            ok=True,
            reason="the model's tensor table was only partly read, so its types "
                   "cannot be judged")

    bound = MAINLINE_TYPE_COUNT if engine_type_count is None else int(engine_type_count)
    ids = sorted(type_counts)
    unknown = [t for t in ids if t not in KNOWN_TYPES and t not in FORK_TYPES]
    # A FORK TYPE IS ONLY A REJECTION WHEN THE ENGINE DOES NOT HAVE IT.
    #
    # This used to be every fork type unconditionally, which contradicted the paragraph
    # above: `engine_type_count` is documented as "the authoritative bound for THAT
    # build", and the branch returned before consulting it. So the PrismML build, whose
    # table ends at 144 and which therefore HAS PQ2_0=142, was told a model using 142 was
    # unloadable — and advised to "install a build of PrismML-Eng/llama.cpp" while
    # running one. Measured: `check_types({0:353, 30:96, 142:402},
    # engine_type_count=144)` returned ok=False.
    #
    # Filtering by the bound makes `forks` mean what the name says — fork types this
    # build LACKS — and lets a fork type the build HAS fall out of every rejection list,
    # so the check reports ok. The comparison is `>=`: the engine rejects any id at or
    # above its table size, so a fork type is missing precisely when it is not below the
    # bound. (`<` here was my own first attempt and it inverted the meaning, keeping
    # exactly the types the engine supports.)
    forks = {t: FORK_TYPES[t][0] for t in ids if t in FORK_TYPES and t >= bound}
    # Types this build is too old for: known to mainline, but at or above its count.
    too_new = [t for t in ids if t not in forks and t >= bound]
    # Above mainline entirely, i.e. not mainline numbering at all — AND not something this
    # engine has. The `t >= bound` clause is the same correction as `forks`: "made for a
    # different engine" is a statement about what the ENGINE lacks, so a fork type inside
    # the engine's own table is not evidence of anything. Without it, a PrismML build was
    # told a PrismML model "was made for a different engine".
    above = [t for t in ids if t > MAINLINE_MAX_TYPE and t not in forks and t >= bound]

    if not unknown and not forks and not too_new and not above:
        return Compatibility(ok=True)

    if forks:
        names = ", ".join(f"{type_name(t)}={t}" for t in sorted(forks))
        repos = sorted(set(forks.values()))
        return Compatibility(
            ok=False,
            fork_types=forks,
            unknown_types=unknown,
            reason=(f"this model uses {names}, which "
                    f"{'are' if len(forks) > 1 else 'is'} private to "
                    f"{', '.join(repos)} — mainline llama.cpp numbers its types only "
                    f"up to {MAINLINE_MAX_TYPE} ({type_name(MAINLINE_MAX_TYPE)}), so "
                    f"NO mainline build can load this file"),
            advice=(f"install a build of {' or '.join(repos)} and point Rigma at it; "
                    f"upgrading the pinned mainline engine will not help"))

    # `above` is checked before `too_new` on purpose. A type beyond mainline's whole
    # range is not a newer type this build lacks — it is different numbering, and
    # telling that user to "upgrade mainline" would send them somewhere useless.
    if above:
        names = ", ".join(f"{type_name(t)}={t}" for t in above)
        return Compatibility(
            ok=False,
            unknown_types=unknown or above,
            reason=(f"this model uses {names}, above mainline's highest type id "
                    f"({MAINLINE_MAX_TYPE}); it was made for a different engine"),
            advice="install the engine this model was made for and point Rigma at it")

    if too_new:
        names = ", ".join(f"{type_name(t)}={t}" for t in too_new)
        return Compatibility(
            ok=False,
            unknown_types=too_new,
            reason=(f"this model uses {names}, which mainline llama.cpp defines but "
                    f"this engine build does not have — its type table ends at "
                    f"{bound}, so it accepts only ids below that"),
            advice=("upgrade the engine build: this one predates that type. A newer "
                    "mainline build accepts it; no fork is needed"))

    names = ", ".join(f"{type_name(t)}={t}" for t in unknown)
    return Compatibility(
        ok=False,
        unknown_types=unknown,
        reason=(f"this model uses {names}, which this build of Rigma does not "
                f"recognise; it may need a newer engine"),
        advice="upgrade the engine pin, or install the engine this model was made for")


def check_gguf(path) -> Compatibility:
    """Read a GGUF's tensor types and judge them. Never raises.

    An unreadable or absent file is NOT reported as incompatible — that is an
    unknown, and claiming a model cannot load because its header could not be read
    would block files that are perfectly fine.
    """
    try:
        from .gguf_meta import read_tensor_index
        idx = read_tensor_index(path)
    except Exception as e:
        return Compatibility(ok=True, reason=f"could not read the model's types: {e}")
    return check_types(idx.type_counts, complete=idx.types_complete)


# --- the engine side: fingerprint a build from its own error ------------------

# Verbatim from llama.cpp's gguf.cpp:
#   "%s: tensor '%s' has invalid ggml type %d. should be in [0, %d)\n"
# The bound is GGML_TYPE_COUNT — a raw enum count that includes permanently-unused
# holes, so it is NOT a capability list. It is, however, a precise readout of which
# enum the binary was compiled from, which makes it a cheap provenance fingerprint.
_TYPE_COUNT_RE = re.compile(r"should be in\s*\[\s*\d+\s*,\s*(?P<n>\d+)\s*\)", re.I)

# Counts measured or sourced for real builds. `GGML_TYPE_COUNT` moves only when a
# type is appended, so these are stable and few.
KNOWN_TYPE_COUNTS: dict[int, tuple[str, str]] = {
    40: ("mainline llama.cpp", "before MXFP4 was appended"),
    42: ("mainline llama.cpp", "before Q2_0 was appended (this is b9867)"),
    43: ("mainline llama.cpp", "before F8_E4M3 was appended"),
    44: ("mainline llama.cpp", "current master (b13037 and later)"),
    144: ("PrismML-Eng/llama.cpp", "branch 'prism' — adds PQ2_0=142, PTQ1_0=143"),
    146: ("PrismML-Eng/llama.cpp",
          "branch 'prism' from prism-b12303 — adds PQ1_0=144, PQ2_0M=145"),
}


def parse_type_count(text: str) -> int | None:
    """The `N` from `should be in [0, N)`, or None. Pure, never raises."""
    m = _TYPE_COUNT_RE.search(text or "")
    return int(m.group("n")) if m else None


def provenance(type_count: int | None) -> tuple[str, str]:
    """(who made this build, how we know) from its type-table size.

    Unknown counts return ("", reason) rather than a guess: a count we have never
    seen is evidence of nothing, and naming the wrong vendor would send a user to
    install the wrong engine.
    """
    if type_count is None:
        return "", "the engine did not report its type table size"
    hit = KNOWN_TYPE_COUNTS.get(type_count)
    if hit:
        return hit[0], hit[1]
    return "", (f"an engine whose type table ends at {type_count}; not a count this "
                f"build of Rigma recognises")


def check_engine(type_counts: dict | None, *, engine_type_count: int | None = None,
                 backend: str = "", complete: bool = True) -> Compatibility:
    """Judge a model against an engine, using the engine's own reported table size.

    Same verdict as `check_types`, but when the engine's `GGML_TYPE_COUNT` is known
    the message can say *which* build the engine is, not merely that it refused:

        before: the engine cannot load this model: invalid ggml type 142
        after:  this engine's type table ends at 42, which is mainline llama.cpp
                before Q2_0 — the model needs PQ2_0=142, private to
                PrismML-Eng/llama.cpp

    `engine_type_count` is the `N` from the engine's own `[0, N)` error, so it is
    measured rather than declared.
    """
    c = check_types(type_counts, complete=complete,
                    engine_type_count=engine_type_count)
    if c.ok:
        # Includes the truncated-read case, where check_types deliberately declines
        # to give a verdict at all. Decorating that with an engine-side explanation
        # would manufacture a refusal out of a partial histogram.
        return c

    who, why = provenance(engine_type_count)
    if who:
        c.reason = f"this engine's type table ends at {engine_type_count} ({who}: {why}); {c.reason}"
    elif engine_type_count is not None:
        c.reason = f"this engine's type table ends at {engine_type_count}; {c.reason}"

    # THIS NOTE USED TO SAY PQ2_0 HAS NO VULKAN KERNEL. It does, and the claim was
    # measurably false. The fork's README lists "Vulkan and SYCL backend support" and
    # carries a Vulkan row in its build table, and its release ships
    # `bin-win-vulkan-x64`; measured on an RX 9070 XT, the PrismML Vulkan build loaded
    # this model's 402 PQ2_0 tensors and served it at ~40 tok/s decode. The old note was
    # read from a card that lists Metal/CUDA/HIP/CPU as *preferred* — a preference, not a
    # capability — and from the existence of a third-party Vulkan fork, which is not
    # evidence either.
    #
    # What is still true and worth saying: PQ2_0 is not in the PREFERRED list for Vulkan,
    # and the fork's own guidance is that `*-Q2_0.gguf` on older repos is the deprecated
    # legacy format that does NOT load on these builds. So the useful advice on Vulkan is
    # to try it, not to avoid it.
    if backend == "vulkan" and any(t in c.fork_types for t in (142, 143)):
        c.advice += ("; PQ2_0/PTQ1_0 are not in PrismML's preferred backend list for "
                     "Vulkan, but the fork does ship a Vulkan build and it loads them — "
                     "the older group-64 `Q2_0` file is the deprecated format and will "
                     "NOT load on these builds, so do not swap to it")
    return c

