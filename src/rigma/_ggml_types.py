"""Print the tensor types one build's ggml library accepts, as JSON.

Run by `engine_caps` as a separate process — never imported — because it loads
the build's own `ggml-base` library, and a fault in a third-party build must not
take Rigma down. Usage: python -I _ggml_types.py <path to ggml-base library>

The count is the build's `GGML_TYPE_COUNT`, read from its own GGUF parser: a
one-tensor file with an out-of-range type makes it log "should be in [0, N)".
No API reports N, and `ggml_type_name` reads past the table without a bound, so
the parser's own check is the only safe way to learn it. Inside [0, N) a hole
(a removed type, or the gap below a fork's private ids) has block size 0, which
the parser rejects too.
"""
import ctypes
import json
import os
import re
import struct
import sys
import tempfile


def _gguf_with_bad_type() -> bytes:
    name = b"probe"
    blob = b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
    blob += struct.pack("<Q", len(name)) + name
    blob += struct.pack("<IQIQ", 1, 32, 0x7FFFFFF0, 0)
    return blob + b"\0" * (32 - len(blob) % 32 + 64)


def main(lib_path: str) -> dict:
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(os.path.dirname(os.path.abspath(lib_path)))
    lib = ctypes.CDLL(lib_path)
    logged: list[str] = []
    log_fn = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)
    on_log = log_fn(lambda level, text, user:
                    logged.append((text or b"").decode("utf-8", "replace")))
    lib.ggml_log_set.argtypes = [log_fn, ctypes.c_void_p]
    lib.ggml_log_set(on_log, None)

    class Params(ctypes.Structure):
        _fields_ = [("no_alloc", ctypes.c_bool), ("ctx", ctypes.c_void_p)]

    lib.gguf_init_from_file.restype = ctypes.c_void_p
    lib.gguf_init_from_file.argtypes = [ctypes.c_char_p, Params]
    fd, path = tempfile.mkstemp(suffix=".gguf")
    try:
        os.write(fd, _gguf_with_bad_type())
        os.close(fd)
        lib.gguf_init_from_file(path.encode(), Params(True, None))
    finally:
        os.unlink(path)
    m = re.search(r"should be in \[\s*\d+\s*,\s*(\d+)\s*\)", "".join(logged))
    if not m:
        return {"error": "the parser did not report its type count"}
    count = int(m.group(1))
    lib.ggml_blck_size.restype = ctypes.c_int64
    lib.ggml_blck_size.argtypes = [ctypes.c_int]
    return {"count": count,
            "types": [t for t in range(count) if lib.ggml_blck_size(t) > 0]}


if __name__ == "__main__":
    try:
        out = main(sys.argv[1])
    except (OSError, AttributeError) as e:
        out = {"error": f"{type(e).__name__}: {e}"}
    print(json.dumps(out))
