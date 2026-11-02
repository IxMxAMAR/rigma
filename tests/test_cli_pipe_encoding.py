"""`rigma list > out.txt` crashed with UnicodeEncodeError on Windows.

A redirected or piped stdout gets the locale encoding (cp1252) with strict
errors, and the CLI prints arrows, dashes and dots in 147 places - `list` died
on the "← running" marker. A console is fine (Python writes it as UTF-16), which
is why it only ever broke for scripts, agents and redirects.
"""
import os
import subprocess

import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1] / "src")


def _run(code: str, io_enc: str = "cp1252") -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}
    env["PYTHONPATH"] = SRC
    env["PYTHONIOENCODING"] = io_enc   # what a Windows pipe gets, on every OS
    return subprocess.run([sys.executable, "-c", code], capture_output=True,
                          env=env, timeout=60)


def test_a_piped_cli_degrades_an_unencodable_glyph_instead_of_crashing():
    r = _run("from rigma.cli import _tolerate_unencodable_output as t\n"
             "t()\nprint('qwen  \u2190 running')")
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    assert r.stdout.decode("cp1252").strip() == "qwen  ? running"


def test_without_it_the_same_print_crashes():
    # the control: proves the environment above reproduces the owner's failure
    r = _run("print('qwen  \u2190 running')")
    assert r.returncode != 0
    assert b"UnicodeEncodeError" in r.stderr


def test_every_command_gets_it():
    # it is wired into the app callback, which typer runs before any command
    r = _run("import sys\nsys.argv = ['rigma', '--version']\n"
             "from rigma.cli import app\n"
             "try:\n    app()\nexcept SystemExit:\n    pass\n"
             "print(sys.stdout.errors)")
    assert r.stdout.decode("cp1252").split()[-1] == "replace"
