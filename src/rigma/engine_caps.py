"""What an engine build can load and accept, asked of the build itself.

Choosing between the pin and a registered fork rested on a type list declared
at registration and on Rigma's own copy of mainline's table, and neither says
anything about the architecture: prism-b10743's table covers a Qwen4 Q4_K file,
and it predates `qwen4exp`. The build answers both questions without a model:

  * tensor types — its own GGUF parser and type table (`_ggml_types.py`);
  * architectures — llama keeps every arch name as a string literal, so the
    model's `general.architecture` is either in the library or not;
  * flags and speculative types — `llama-server --help`
    (`spec_decode.probe_llamacpp`).

Measured on this machine (2026-12-07): b13037 takes types 0..43 and knows
qwen4exp; prism-b10743 takes 0..42, 142 and 143 and does not know qwen4exp;
b9867 takes 0..41. Every answer is memoised on the file's identity
(`engine_build._file_key`), so swapping a build in place is noticed.
"""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from . import spec_decode
from .engine_build import _file_key
from .engine_compat import FORK_TYPES

_GGML_LIBS = ("ggml-base.dll", "libggml-base.so", "libggml-base.dylib")
_LLAMA_LIBS = ("llama.dll", "libllama.so", "libllama.dylib")
_PROBE = Path(__file__).with_name("_ggml_types.py")
_PROBE_TIMEOUT = 20.0


@dataclass(frozen=True)
class TypeTable:
    count: int                 # the build's GGML_TYPE_COUNT
    types: frozenset           # the ids in [0, count) its parser accepts


_TYPES: dict[tuple, TypeTable | None] = {}
_ARCHS: dict[tuple, bool] = {}
_HELP: dict[tuple, spec_decode.EngineSpecCaps] = {}


def _beside(exe: Path, names: tuple) -> Path | None:
    return next((exe.parent / n for n in names if (exe.parent / n).is_file()), None)


def type_table(exe: str | Path) -> TypeTable | None:
    """The tensor types this build loads, or None when it cannot be asked (a
    static build with no ggml-base library, or one too old to log through
    `ggml_log_set`)."""
    lib = _beside(Path(exe), _GGML_LIBS)
    if lib is None:
        return None
    key = _file_key(lib)
    if key in _TYPES:
        return _TYPES[key]
    try:
        cp = subprocess.run([sys.executable, "-I", str(_PROBE), str(lib)],
                            capture_output=True, text=True, timeout=_PROBE_TIMEOUT,
                            stdin=subprocess.DEVNULL, cwd=str(_PROBE.parent))
        got = json.loads(cp.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return None            # a busy machine is asked again next time
    except (OSError, ValueError, IndexError):
        got = {}
    table = (TypeTable(int(got["count"]), frozenset(int(t) for t in got["types"]))
             if "count" in got else None)
    _TYPES[key] = table
    return table


def knows_arch(exe: str | Path, arch: str) -> bool | None:
    """Whether this build's loader knows `arch`, None when that cannot be read.

    Matched as the name plus its terminating NUL, not as a whole NUL-delimited
    string: the linker stores a literal that is the tail of a longer one inside
    it (b13037 keeps "q2_0" in "tq2_0"), so requiring a NUL before the name
    misses names the build has.
    """
    if not arch:
        return None
    exe = Path(exe)
    lib = _beside(exe, _LLAMA_LIBS) or exe
    key = (_file_key(lib), arch)
    if key not in _ARCHS:
        try:
            _ARCHS[key] = arch.encode() + b"\0" in lib.read_bytes()
        except OSError:
            return None
    return _ARCHS[key]


def help_caps(exe: str | Path) -> spec_decode.EngineSpecCaps:
    """`spec_decode.probe_llamacpp`, memoised on the binary. An answer that could
    not be read is not kept, so a transient failure is asked again, and neither
    is one for a file that could not be stat'ed: it has no identity to key on."""
    key = _file_key(Path(exe))
    if key in _HELP:
        return _HELP[key]
    caps = spec_decode.probe_llamacpp(exe)
    if caps is not None and caps.flags is not None and key[1] >= 0:
        _HELP[key] = caps
    return caps


def loads(exe: str | Path, arch: str, type_ids) -> bool | None:
    """Whether this build can load a model of `arch` made of `type_ids`.

    False when the build refuses a type or does not know the architecture; True
    when its type table covers the file and it knows the arch (or the arch could
    not be read); None when its type table could not be read, which is no
    evidence either way."""
    table = type_table(exe)
    if table is not None and not {int(t) for t in type_ids} <= table.types:
        return False
    if knows_arch(exe, arch) is False:
        return False
    return None if table is None else True


def is_fork(exe: str | Path) -> bool:
    """Whether this build carries a fork's private type ids (`FORK_TYPES`)."""
    table = type_table(exe)
    return table is not None and any(t in FORK_TYPES for t in table.types)
