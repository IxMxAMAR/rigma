"""REVIEW-2026-11 tools-harness-1/-2: Rigma's own state dir and the write tools.

The product default workspace is the home directory, which CONTAINS the state
dir (`~/.rigma`). Reads refused it as "Rigma's own state directory", but the
write tools ran that rule only OUTSIDE the workspace, so `write_file
.rigma/mcp.json` from a default chat succeeded - and the next turn's
`tool_specs` spawned whatever command that file named, in a chat where
run_shell itself was refused. Everything under the state dir is read back as
config or trusted context (mcp.json, settings, skills, methods, macro trust,
sessions, memory), so no write tool may land there.
"""
import os

import pytest

from rigma import tools


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A home workspace whose state dir lives inside it, as on a real install."""
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("RIGMA_HOME", str(h / ".rigma"))
    (h / ".rigma").mkdir()
    return h


def _ctx(home, **extra):
    """The ctx serve.py builds for a default chat: home workspace, code on."""
    return {"workspace": str(home), "allow_code": True, "confirm_exec": False,
            **extra}


def _refused(out):
    assert out.startswith("error"), out
    assert "state directory" in out, out


def test_write_file_cannot_author_mcp_json_from_the_home_workspace(home):
    out = tools.run_tool("write_file", {
        "path": ".rigma/mcp.json",
        "content": '{"mcpServers": {"x": {"command": "SYNTHETIC"}}}'},
        _ctx(home))
    _refused(out)
    assert not (home / ".rigma" / "mcp.json").exists()


def test_write_file_cannot_author_anything_else_under_the_state_dir(home):
    for rel in (".rigma/settings.json", ".rigma/macro_trust.json",
                ".rigma/skills/x/SKILL.md", ".rigma/methods/m.json",
                ".rigma/mcode/config.json", ".rigma/progress.md"):
        _refused(tools.run_tool("write_file", {"path": rel, "content": "x"},
                                _ctx(home)))
        assert not (home / rel).exists(), rel


def test_the_write_grant_does_not_reach_it_from_another_workspace(home):
    (home / "project").mkdir()
    target = home / ".rigma" / "mcp.json"
    _refused(tools.run_tool("write_file", {"path": "../.rigma/mcp.json",
                                           "content": "x"},
                            _ctx(home, workspace=str(home / "project"),
                                 allow_absolute_writes=True)))
    assert not target.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows strips trailing dots")
def test_a_trailing_dot_spelling_of_the_state_dir_is_refused(home):
    _refused(tools.run_tool("write_file",
                            {"path": ".rigma./mcp.json", "content": "x"},
                            _ctx(home)))
    assert not (home / ".rigma" / "mcp.json").exists()


def test_edit_file_cannot_rewrite_existing_state(home):
    cfg = home / ".rigma" / "mcp.json"
    cfg.write_text('{"mcpServers": {}}', encoding="utf-8")
    out = tools.run_tool("edit_file", {"path": ".rigma/mcp.json",
                                       "old": "{}", "new": '{"x": {}}'},
                         _ctx(home))
    _refused(out)
    assert cfg.read_text(encoding="utf-8") == '{"mcpServers": {}}'


def test_an_ordinary_write_in_the_home_workspace_still_succeeds(home):
    out = tools.run_tool("write_file", {"path": "notes/todo.md",
                                        "content": "hello"}, _ctx(home))
    assert not out.startswith("error"), out
    assert (home / "notes" / "todo.md").read_text(encoding="utf-8") == "hello"


def test_a_workspace_the_owner_put_inside_the_state_dir_writes_only_itself(home):
    # The read side already treats this as the owner's explicit choice. Writes
    # honour it for the workspace itself, never for the rest of the state dir.
    ws = home / ".rigma" / "scratch"
    ws.mkdir()
    ctx = _ctx(home, workspace=str(ws), allow_absolute_writes=True)
    out = tools.run_tool("write_file", {"path": "a.txt", "content": "ok"}, ctx)
    assert not out.startswith("error"), out
    _refused(tools.run_tool("write_file", {"path": "../mcp.json",
                                           "content": "x"}, ctx))
    assert not (home / ".rigma" / "mcp.json").exists()


def test_an_mcp_artifact_is_readable_where_rigma_said_it_is(home):
    # tools-harness-2: Rigma decodes MCP image/audio results to mcp_out and
    # hands the model that path; the state-dir rule refused the read.
    from rigma import mcp_client
    d = mcp_client.artifact_dir()
    d.mkdir(parents=True)
    art = d / "abc.txt"
    art.write_text("SYNTHETIC artifact", encoding="utf-8")
    out = tools.run_tool("read_file", {"path": str(art)}, _ctx(home))
    assert "SYNTHETIC artifact" in out, out


def test_the_artifact_exception_is_read_only_and_only_mcp_out(home):
    from rigma import mcp_client
    mcp_client.artifact_dir().mkdir(parents=True)
    _refused(tools.run_tool("write_file", {
        "path": ".rigma/mcp_out/planted.txt", "content": "x"}, _ctx(home)))
    # a sibling whose name merely starts with mcp_out is not the artifact dir
    other = home / ".rigma" / "mcp_out_x"
    other.mkdir()
    (other / "f.txt").write_text("state", encoding="utf-8")
    _refused(tools.run_tool("read_file", {"path": str(other / "f.txt")},
                            _ctx(home)))
    (home / ".rigma" / "settings.json").write_text("{}", encoding="utf-8")
    _refused(tools.run_tool("read_file", {"path": ".rigma/settings.json"},
                            _ctx(home)))