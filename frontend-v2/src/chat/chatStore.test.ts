// The regression suite for the wrong-row bug class (caught live twice on
// 2026-07-21). These tests pin the id-keyed contract of the pure reducer.
//
// The second half drives the store itself against a fake server, because the
// worst failure this file guards is not a wrong row but a wrong CHAT: a turn
// that finishes after you clicked another session used to write its
// transcript into that session's pane, and one regenerate then saved it over
// the other chapter.
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  alreadySaved, applyEvent, durableFromEvent, emptyTurn, errText, promptSurvived,
  selectAnyStreaming, selectStreaming, STOPPED_SUFFIX, useChat,
  type StreamingTurn,
} from "./chatStore";
import type { ChatMessage } from "../lib/api";
import { makeSseParser } from "../lib/sse";

const feed = (turn: StreamingTurn, evs: [string, unknown][]) =>
  evs.reduce((t, [event, data]) => applyEvent(t, { event, data }), turn);

describe("applyEvent chips", () => {
  it("keys results by id, not arrival order", () => {
    // the live failure: chip A, chip B, result A — order-matching hung
    // A's result on B. Id-matching cannot.
    const t = feed(emptyTurn(), [
      ["tool", { id: "a", name: "read_file", args: { path: "1.txt" } }],
      ["tool", { id: "b", name: "read_file", args: { path: "2.txt" } }],
      ["tool_result", { id: "b", name: "read_file", result: "two" }],
    ]);
    expect(t.chips.find((c) => c.id === "a")?.state).toBe("running");
    expect(t.chips.find((c) => c.id === "b")?.state).toBe("done");
    expect(t.chips.find((c) => c.id === "b")?.result).toBe("two");
  });

  it("same-name parallel calls resolve independently", () => {
    const t = feed(emptyTurn(), [
      ["tool", { id: "a", name: "write_file" }],
      ["tool", { id: "b", name: "write_file" }],
      ["tool_result", { id: "a", result: "one" }],
      ["tool_result", { id: "b", result: "two" }],
    ]);
    expect(t.chips.map((c) => c.result)).toEqual(["one", "two"]);
  });

  it("id-less legacy results fall back to first open chip", () => {
    const t = feed(emptyTurn(), [
      ["tool", { name: "read_file" }],
      ["tool", { name: "read_file" }],
      ["tool_result", { result: "first" }],
    ]);
    expect(t.chips[0].state).toBe("done");
    expect(t.chips[0].result).toBe("first");
    expect(t.chips[1].state).toBe("running");
  });

  it("a result never resolves an already-done chip", () => {
    const t = feed(emptyTurn(), [
      ["tool", { id: "a", name: "x" }],
      ["tool_result", { id: "a", result: "one" }],
      ["tool_result", { id: "a", result: "dupe" }],
    ]);
    expect(t.chips[0].result).toBe("one");
  });

  it("is pure: input turn is never mutated", () => {
    const before = emptyTurn();
    applyEvent(before, { event: "tool", data: { id: "a", name: "x" } });
    expect(before.chips).toEqual([]);
  });
});

describe("applyEvent text/thinking/errors", () => {
  it("accumulates deltas and thinking separately", () => {
    const t = feed(emptyTurn(), [
      ["think", { delta: "hm " }],
      ["think", { delta: "ok" }],
      ["message", { delta: "Hel" }],
      ["message", { delta: "lo" }],
    ]);
    expect(t.thinking).toBe("hm ok");
    expect(t.text).toBe("Hello");
  });

  it("captures errors without losing partial text", () => {
    const t = feed(emptyTurn(), [
      ["message", { delta: "partial" }],
      ["error", { message: "engine died" }],
    ]);
    expect(t.text).toBe("partial");
    expect(t.error).toBe("engine died");
  });
});

describe("sse parser", () => {
  it("reassembles events across chunk boundaries", () => {
    const parse = makeSseParser();
    const a = parse('event: tool\ndata: {"id": "a", "na');
    const b = parse('me": "read_file"}\n\ndata: {"delta": "hi"}\n\n');
    expect(a).toEqual([]);
    expect(b).toHaveLength(2);
    expect(b[0].event).toBe("tool");
    expect((b[1].data as { delta: string }).delta).toBe("hi");
  });

  it("drops [DONE] and malformed frames without crashing", () => {
    const parse = makeSseParser();
    const evs = parse("data: [DONE]\n\ndata: {broken\n\ndata: {\"delta\": \"x\"}\n\n");
    expect(evs).toHaveLength(1);
  });
});

describe("grounded sources (UIUX-22)", () => {
  it("folds a citations event into the turn", () => {
    const t = applyEvent(emptyTurn(), {
      event: "citations",
      data: { sources: [{ source: "notes/a.md", snippet: "the answer is 42" }] },
    });
    expect(t.sources).toEqual([
      { source: "notes/a.md", snippet: "the answer is 42" },
    ]);
  });

  it("appends across rounds, because the server sends only what it added", () => {
    let t = applyEvent(emptyTurn(), {
      event: "citations", data: { sources: [{ source: "a.md" }] },
    });
    t = applyEvent(t, {
      event: "citations", data: { sources: [{ source: "b.md" }] },
    });
    expect(t.sources.map((s) => s.source)).toEqual(["a.md", "b.md"]);
  });

  it("carries a page only when it is a real page number", () => {
    const t = applyEvent(emptyTurn(), {
      event: "citations",
      data: { sources: [
        { source: "a.pdf", page: 7 },
        { source: "b.pdf", page: 0 },        // not a page
        { source: "c.pdf", page: "x" },      // not a number
        { source: "d.pdf", page: 2.5 },      // not a page number
      ] },
    });
    expect(t.sources.map((s) => s.page)).toEqual([7, undefined, undefined,
                                                  undefined]);
  });

  it("drops an entry with no usable source rather than rendering an empty chip", () => {
    const t = applyEvent(emptyTurn(), {
      event: "citations",
      data: { sources: [
        { source: "  " },        // blank
        { snippet: "orphan" },   // missing
        "a.md",                  // not an object
        null,
        { source: "real.md" },
      ] },
    });
    expect(t.sources).toEqual([{ source: "real.md", snippet: "" }]);
  });

  it("is a no-op when the event carries nothing usable", () => {
    const before = emptyTurn();
    for (const data of [{}, { sources: [] }, { sources: "nope" },
                        { sources: null }]) {
      const after = applyEvent(before, { event: "citations", data });
      // identity, so React does not re-render on an empty event
      expect(after).toBe(before);
    }
  });
});

describe("macro turns", () => {
  it("folds macro_step into the turn", () => {
    const t = applyEvent(emptyTurn(), {
      event: "macro_step",
      data: { index: 0, total: 3, kind: "tool", label: "Finish chapter" },
    });
    expect(t.macro).toEqual({ label: "Finish chapter", index: 0, total: 3 });
  });

  it("keeps chips while stepping, and tracks the current step", () => {
    let t = applyEvent(emptyTurn(), {
      event: "macro_step",
      data: { index: 0, total: 2, kind: "tool", label: "M" },
    });
    t = applyEvent(t, { event: "tool", data: { id: "m0", name: "read_file" } });
    t = applyEvent(t, {
      event: "macro_step",
      data: { index: 1, total: 2, kind: "prompt", label: "M" },
    });
    expect(t.macro?.index).toBe(1);
    expect(t.chips).toHaveLength(1);
  });

  it("clears the macro banner when the macro is done", () => {
    let t = applyEvent(emptyTurn(), {
      event: "macro_step",
      data: { index: 0, total: 1, kind: "note", label: "M" },
    });
    t = applyEvent(t, { event: "macro_done", data: { steps: 1 } });
    expect(t.macro).toBeNull();
  });

  it("a plain chat turn never grows a macro banner", () => {
    const t = feed(emptyTurn(), [["message", { delta: "hi" }]]);
    expect(t.macro).toBeNull();
  });
});

// Stop used to throw the partial reply away: the turn never reaches the
// server's persist step, so what was on screen was the only copy. send() now
// appends it — exactly once, which is what alreadySaved() decides.
describe("which backend drove a turn", () => {
  it("names the backend from the harness event sent at the START of the turn", () => {
    // An external turn can run for a minute before its first token, so the
    // server names the backend up front rather than with the reply.
    const t = applyEvent(emptyTurn(), {
      event: "harness",
      data: { name: "dsh", label: "DeepSeek Harness" },
    });
    expect(t.harness).toBe("dsh");
    expect(t.harnessLabel).toBe("DeepSeek Harness");
  });

  it("is not set by the meta payloads, which mean other things", () => {
    // `meta` carries ctx and timings at the end of a turn and a new title from
    // the auto-titler. Backend identity is its own event so that a context
    // update can never set the badge — and so that a failed turn, which
    // suppresses meta, still says which backend ran.
    const t = feed(emptyTurn(), [
      ["harness", { name: "dsh", label: "DeepSeek Harness" }],
      ["meta", { ctx: 32768, prompt_tokens: 900, predicted_per_second: 41 }],
      ["meta", { title: "A new title" }],
    ]);
    expect(t.harness).toBe("dsh");
    expect(t.harnessLabel).toBe("DeepSeek Harness");
  });

  it("leaves the backend unnamed when the event carries nothing", () => {
    const t = applyEvent(emptyTurn(), { event: "harness", data: {} });
    expect(t.harness).toBe("");
    expect(t.harnessLabel).toBe("");
  });

  it("keeps a server notice on the turn instead of dropping it", () => {
    // The reducer had no `notice` case, so every status line the server sent —
    // including the one explaining that an external backend is driving, with
    // none of Rigma's tool-call repair behind it — fell through the default.
    const t = applyEvent(emptyTurn(), {
      event: "notice",
      data: { note: "an external agent is driving this turn" },
    });
    expect(t.notices).toEqual(["an external agent is driving this turn"]);
  });

  it("ignores an empty notice rather than rendering a blank line", () => {
    const t = applyEvent(emptyTurn(), { event: "notice", data: {} });
    expect(t.notices).toEqual([]);
  });
});

describe("stopped-turn persistence", () => {
  const asst = (content: string): ChatMessage =>
    ({ role: "assistant", content }) as ChatMessage;
  const user = (content: string): ChatMessage =>
    ({ role: "user", content }) as ChatMessage;

  it("appends when the server saved nothing", () => {
    expect(alreadySaved([user("go")], "The answer begins here")).toBe(false);
  });

  it("does not append twice when the abort landed after the save", () => {
    // the race: stop() fires while the turn is already persisting
    const partial = "The answer begins here and keeps going";
    const saved = [user("go"), asst(partial + STOPPED_SUFFIX)];
    expect(alreadySaved(saved, partial)).toBe(true);
  });

  it("still matches when the saved copy was reworked around the text", () => {
    // <think> stripping and the suffix mean the two are never identical
    const partial = "Here is the plan you asked for, step one";
    const saved = [asst("Here is the plan you asked for, step one — more")];
    expect(alreadySaved(saved, partial)).toBe(true);
  });

  it("a trailing USER message never counts as the saved reply", () => {
    expect(alreadySaved([asst("older"), user("go")], "anything")).toBe(false);
  });

  it("empty or whitespace-only partials are never appended", () => {
    expect(alreadySaved([], "")).toBe(false);
    expect(alreadySaved([asst("x")], "   ")).toBe(false);
  });

  it("an empty transcript is safe to check", () => {
    expect(alreadySaved([], "text")).toBe(false);
  });

  it("the marker says the user stopped it, not the model", () => {
    expect(STOPPED_SUFFIX).toMatch(/stopped/i);
    expect(STOPPED_SUFFIX).toMatch(/partial/i);
  });
});

// ---------------------------------------------------------------------------
// Store-level regressions. A fake server stands in for the REST surface: the
// store's whole job here is deciding WHICH chat a finished turn belongs to,
// and that decision is invisible to a pure-function test.

const h = vi.hoisted(() => ({
  streamChat: vi.fn(),
  runMacroStream: vi.fn(),
  api: {
    listSessions: vi.fn(),
    getSession: vi.fn(),
    createSession: vi.fn(),
    updateSession: vi.fn(),
    deleteSession: vi.fn(),
    stopSession: vi.fn(async () => ({ ok: true, stopped: true })),
    listHarnesses: vi.fn(),
  },
}));

vi.mock("../lib/api", () => ({ api: h.api }));
vi.mock("../lib/methods", () => ({ runMacroStream: h.runMacroStream }));
vi.mock("../lib/sse", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../lib/sse")>()),
  streamChat: h.streamChat,
}));

interface FakeSession {
  id: string;
  title: string;
  messages: ChatMessage[];
}

const PRISTINE = useChat.getState();
const tick = () => new Promise<void>((r) => setTimeout(r, 0));
const asUser = (t: string) => ({ role: "user", content: t }) as ChatMessage;
const asAsst = (t: string) => ({ role: "assistant", content: t }) as ChatMessage;

describe("store: choosing an agent backend", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    useChat.setState(PRISTINE, true);
  });

  it("takes the current backend from the session it opens", async () => {
    h.api.getSession.mockResolvedValue(
      { id: "A", title: "a", messages: [], harness: "dsh" });
    await useChat.getState().open("A");
    expect(useChat.getState().harness).toBe("dsh");
  });

  it("defaults to the built-in when the session does not say", async () => {
    h.api.getSession.mockResolvedValue({ id: "A", title: "a", messages: [] });
    await useChat.getState().open("A");
    expect(useChat.getState().harness).toBe("native");
  });

  it("sends the permission mode to the SERVER, not just to this screen", async () => {
    // It is the agent backend's own setting and it changes what the NEXT turn
    // may do, so a value that only lived in this tab would be a lie.
    await useChat.getState().open("A");
    await useChat.getState().setPermission("smart");
    expect(h.api.updateSession).toHaveBeenCalledWith("A", { permission: "smart" });
    expect(useChat.getState().permission).toBe("smart");
  });

  it("takes the permission mode from the session it opens", async () => {
    h.api.getSession.mockResolvedValue(
      { id: "A", title: "a", messages: [], permission: "off" });
    await useChat.getState().open("A");
    expect(useChat.getState().permission).toBe("off");
  });

  it("puts the permission mode back when the server refuses it", async () => {
    // `ask` is refused by the backend itself, so the server can say no. Leaving
    // it on screen would make the next turn's failure look like something else.
    await useChat.getState().open("A");
    await useChat.getState().setPermission("smart");
    h.api.updateSession.mockRejectedValueOnce(new Error("permission: no"));
    await useChat.getState().setPermission("off");
    expect(useChat.getState().permission).toBe("smart");
    expect(useChat.getState().lastError).toBeTruthy();
  });

  it("keeps the new backend when the server accepts it", async () => {
    h.api.getSession.mockResolvedValue({ id: "A", title: "a", messages: [] });
    h.api.updateSession.mockResolvedValue({ id: "A" });
    await useChat.getState().open("A");
    await useChat.getState().setHarness("dsh");
    expect(useChat.getState().harness).toBe("dsh");
    expect(h.api.updateSession).toHaveBeenCalledWith("A", { harness: "dsh" });
  });

  it("puts the old backend back when the server refuses the new one", async () => {
    // The server validates this write and refuses a backend it cannot run, so
    // unlike every other session patch this one must not swallow the failure:
    // the picker would show a backend the next turn will not actually use.
    h.api.getSession.mockResolvedValue({ id: "A", title: "a", messages: [] });
    h.api.updateSession.mockRejectedValue(
      new Error("MiniMax Code cannot run a turn yet: the adapter is not "
                + "written yet"));
    await useChat.getState().open("A");
    await useChat.getState().setHarness("mcode");
    expect(useChat.getState().harness).toBe("native");
    expect(useChat.getState().lastError).toMatch(/cannot run a turn yet/);
  });

  // R3-UI-1. On a fresh page `currentId` is null — a chat exists only once one
  // is opened or a first message is sent — but the Sidecar renders its harness
  // picker and grant checkboxes anyway. Every one of those writes used to
  // `if (!currentId) return`, so the controls looked live and did nothing: the
  // dropdown snapped back and the boxes could not be ticked, with no message.
  describe("a per-chat setting with no chat open", () => {
    it("creates the chat instead of dropping the change", async () => {
      expect(useChat.getState().currentId).toBeNull();
      h.api.createSession.mockResolvedValue({ id: "NEW", messages: [] });
      h.api.updateSession.mockResolvedValue({ id: "NEW" });

      await useChat.getState().setHarness("dsh");

      expect(h.api.createSession).toHaveBeenCalled();
      expect(h.api.updateSession).toHaveBeenCalledWith("NEW", { harness: "dsh" });
      expect(useChat.getState().harness).toBe("dsh");
      expect(useChat.getState().currentId).toBe("NEW");
    });

    it("creates the chat for a permission change too", async () => {
      h.api.createSession.mockResolvedValue({ id: "NEW", messages: [] });
      h.api.updateSession.mockResolvedValue({ id: "NEW" });

      await useChat.getState().setPermission("smart");

      expect(h.api.updateSession).toHaveBeenCalledWith("NEW",
                                                      { permission: "smart" });
      expect(useChat.getState().permission).toBe("smart");
    });

    it("reuses the chat already open rather than making another", async () => {
      h.api.getSession.mockResolvedValue({ id: "A", title: "a", messages: [] });
      h.api.updateSession.mockResolvedValue({ id: "A" });
      await useChat.getState().open("A");
      h.api.createSession.mockClear();

      await useChat.getState().setHarness("dsh");

      expect(h.api.createSession).not.toHaveBeenCalled();
      expect(h.api.updateSession).toHaveBeenCalledWith("A", { harness: "dsh" });
    });

    it("still reports the failure when the chat cannot be created", async () => {
      // The change is not silently lost: the picker must not show a backend
      // that was never saved.
      h.api.createSession.mockRejectedValue(new Error("server down"));

      await useChat.getState().setHarness("dsh");

      expect(useChat.getState().harness).toBe("native");
      expect(useChat.getState().lastError).toMatch(/server down/);
    });

    it("does not create a chat for a value that did not change", async () => {
      // Opening a chat on every stray click of an unchanged select would litter
      // the rail with empty chats.
      h.api.createSession.mockClear();
      await useChat.getState().setHarness("native");
      expect(h.api.createSession).not.toHaveBeenCalled();
    });
  });
});

// R3-UI-2. Failures that were invisible: a write that was dropped, a failure
// reported as an empty list, and one destructive write ordered before the guard
// that was supposed to prevent it.
describe("store: a failed write is never silent", () => {
  beforeEach(() => {
    // resetAllMocks, not clearAllMocks: `clear` keeps the mock IMPLEMENTATION
    // from a previous test, so the regenerate test below inherited an
    // implementation that switched chats and its guard fired for the wrong
    // reason. It passed the fix and failed the test — the worst kind of green.
    vi.resetAllMocks();
    useChat.setState(PRISTINE, true);
  });

  it("regenerate sets the reply aside BEFORE the destructive write", async () => {
    // R3-UI-2, and the reason the obvious fix was wrong. msgs has the last
    // assistant reply POPPED OFF, so the PUT persists a transcript that no
    // longer contains it; the set-aside take is then the only copy left.
    //
    // That take used to be recorded AFTER the write and AFTER the ownership
    // guard. So switching chats during the round-trip lost the reply twice: the
    // server no longer had it, and the take that could restore it was never
    // recorded. Moving the guard earlier does NOT close this — the guard reads
    // currentId and proceeds, because the switch happens while the write is
    // in flight, which is exactly the reported race.
    //
    // The only ordering that cannot lose it is to record the take first, which
    // is what this asserts: the take is present even though the write was
    // abandoned, so the reply is recoverable.
    h.api.getSession.mockResolvedValue({
      id: "A", title: "a",
      messages: [asUser("hi"), asAsst("the reply")],
    });
    await useChat.getState().open("A");

    // the user clicks another chat in the rail while the PUT is in flight
    h.api.updateSession.mockImplementation(async () => {
      useChat.setState({ currentId: "B" });
      return {};
    });
    await useChat.getState().regenerate();

    // the take survives, keyed to the chat it came from
    expect(useChat.getState().pendingVariants.A).toEqual({
      content: "the reply", variants: [] });
    // and the regenerated turn was NOT started in the chat the user left
    expect(h.api.updateSession.mock.calls.map(
      (c) => (c as unknown[])[0])).not.toContain("B");
  });

  it("regenerate does write, and keeps the take, when you stay put", async () => {
    // The other half, so the fix cannot be "make regenerate do nothing". A test
    // that only asserted "no write" would pass against code that never writes.
    h.api.getSession.mockResolvedValue({
      id: "A", title: "a",
      messages: [asUser("hi"), asAsst("the reply")],
    });
    await useChat.getState().open("A");
    h.api.updateSession.mockResolvedValue({});
    // the regenerated turn is held open, so the end-of-turn cleanup that clears
    // pendingVariants does not run and we can observe what was set aside
    let release!: () => void;
    h.streamChat.mockImplementation(async () => {
      await new Promise<void>((r) => { release = r; });
    });

    const done = useChat.getState().regenerate();
    await tick();
    await tick();

    expect(h.api.updateSession).toHaveBeenCalledWith("A",
      { messages: [asUser("hi")] });
    expect(useChat.getState().pendingVariants.A).toEqual({
      content: "the reply", variants: [] });

    release();
    await done;
  });

  it("duplicateChat reports a refused duplicate instead of doing nothing", async () => {
    // `r.ok` was never checked and a bare `catch {}` swallowed the rest, so a
    // 404 resolved cleanly with `d.id` undefined: no chat, no error, no state
    // change — indistinguishable from a duplicate that worked.
    vi.stubGlobal("fetch", vi.fn(async () => new Response(
      JSON.stringify({ error: "no such session" }),
      { status: 404, headers: { "content-type": "application/json" } })));
    try {
      await useChat.getState().duplicateChat("gone");
      expect(useChat.getState().lastError).toMatch(/no such session/);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("search reports a failure rather than leaving the full list on screen", async () => {
    // Leaving every chat visible makes the filter look like it matched
    // everything, so the reader concludes no chat matches — the search never
    // ran, and nothing said so.
    vi.stubGlobal("fetch", vi.fn(async () => new Response(
      JSON.stringify({ error: "search is down" }),
      { status: 500, headers: { "content-type": "application/json" } })));
    try {
      await useChat.getState().search("anything");
      expect(useChat.getState().lastError).toMatch(/search is down/);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("flipVariant rolls back and reports a failed write", async () => {
    // The other take appeared instantly and looked saved; on reload it was back
    // to the old one with nothing anywhere saying the write had failed.
    const last = { ...asAsst("take two"), variants: ["take one"] };
    useChat.setState({ currentId: "A", messages: [asUser("hi"), last] });
    h.api.updateSession.mockRejectedValue(new Error("write refused"));

    await useChat.getState().flipVariant(1);

    expect(useChat.getState().lastError).toMatch(/write refused/);
    // rolled back: the live content is the take that was on screen before
    const after = useChat.getState().messages[1];
    expect(after.content).toBe("take two");
  });
});

describe("store: one chat's turn never lands in another chat", () => {
  let server: Record<string, FakeSession>;
  /** resolve the turn the fake engine is holding open, per session */
  let release: Record<string, () => void>;

  /** streamChat that emits one delta and then waits to be released. */
  const holdOpen = () =>
    h.streamChat.mockImplementation(
      async (sid: string, _body: unknown,
             onEvent: (ev: { event: string; data: unknown }) => void) => {
        onEvent({ event: "message", data: { delta: `reply for ${sid}` } });
        await new Promise<void>((r) => { release[sid] = r; });
      });

  beforeEach(() => {
    vi.clearAllMocks();
    useChat.setState(PRISTINE, true);
    release = {};
    server = {
      A: { id: "A", title: "chapter one", messages: [asUser("open A")] },
      B: { id: "B", title: "chapter two",
           messages: [asUser("open B"), asAsst("B's own reply")] },
    };
    h.api.listSessions.mockResolvedValue([]);
    h.api.getSession.mockImplementation(async (id: string) => {
      const s = server[id];
      if (!s) throw new Error("no such session");
      return { ...s, messages: [...s.messages] };
    });
    h.api.updateSession.mockImplementation(
      async (id: string, patch: Record<string, unknown>) => {
        Object.assign(server[id], patch);
        return server[id];
      });
    h.api.createSession.mockImplementation(async () => {
      server.C = { id: "C", title: "New chat", messages: [] };
      return { ...server.C };
    });
    h.api.deleteSession.mockResolvedValue({});
  });

  it("a reply finishing after you switch chats stays out of the other pane",
     async () => {
    holdOpen();
    await useChat.getState().open("A");
    const turn = useChat.getState().send("write more");
    await tick();
    await useChat.getState().open("B");
    // the engine finishes A while B is the chat on screen
    server.A.messages = [...server.A.messages, asUser("write more"),
                         asAsst("reply for A")];
    release.A();
    await turn;
    expect(useChat.getState().currentId).toBe("B");
    expect(useChat.getState().messages).toEqual(server.B.messages);
    // and nothing of A's was written over B's session
    expect(h.api.updateSession).not.toHaveBeenCalled();
    expect(server.B.messages).toHaveLength(2);
  });

  it("stop cancels the chat you are looking at, not the last turn started",
     async () => {
    const signals: Record<string, AbortSignal> = {};
    h.streamChat.mockImplementation(
      async (sid: string, _body: unknown, _on: unknown, signal: AbortSignal) => {
        signals[sid] = signal;
        await new Promise<void>((_res, rej) => {
          signal.addEventListener("abort", () =>
            rej(Object.assign(new Error("aborted"), { name: "AbortError" })));
        });
      });
    await useChat.getState().open("A");
    const a = useChat.getState().send("in A");
    await tick();
    await useChat.getState().open("B");
    const b = useChat.getState().send("in B");
    await tick();
    await useChat.getState().open("A");
    useChat.getState().stop();
    // the server is told first; the local stream drops once that has settled
    await tick();
    expect(signals.A.aborted).toBe(true);
    expect(signals.B.aborted).toBe(false);
    await useChat.getState().open("B");
    useChat.getState().stop();
    await tick();
    await Promise.all([a, b]);
  });

  it("asks the SERVER to stop, not just this browser's stream", async () => {
    // Aborting the fetch only ends this browser's end of it. The server's turn
    // runs on — and for an external agent, so does its process and every
    // subagent it spawned — while the transcript says "stopped". The order is
    // the point: a disconnect processed before the stop would tear down the
    // registry entry the stop route reads, and the stop would do nothing.
    const signals: Record<string, AbortSignal> = {};
    h.streamChat.mockImplementation(
      async (sid: string, _body: unknown, _on: unknown, signal: AbortSignal) => {
        signals[sid] = signal;
        await new Promise<void>((_res, rej) => {
          signal.addEventListener("abort", () =>
            rej(Object.assign(new Error("aborted"), { name: "AbortError" })));
        });
      });
    await useChat.getState().open("A");
    const a = useChat.getState().send("write");
    await tick();
    useChat.getState().stop();
    expect(h.api.stopSession).toHaveBeenCalledWith("A");
    expect(signals.A.aborted).toBe(false);   // asked for before letting go
    await tick();
    expect(signals.A.aborted).toBe(true);
    await a;
  });

  it("re-opening a chat mid-reply does not let a second turn start in it",
     async () => {
    holdOpen();
    await useChat.getState().open("A");
    const turn = useChat.getState().send("first");
    await tick();
    await useChat.getState().open("B");
    await useChat.getState().open("A");
    void useChat.getState().send("second");
    await tick();
    expect(h.streamChat).toHaveBeenCalledTimes(1);
    release.A();
    await turn;
  });

  it("re-opening a streaming chat does not draw the server checkpoint beside the live turn",
     async () => {
    // (REVIEW-2026-11 frontend-1)
    holdOpen();
    await useChat.getState().open("A");
    const turn = useChat.getState().send("first");
    await tick();
    await useChat.getState().open("B");
    server.A.messages = [asUser("first"),
      { role: "assistant", content: "saved so far", partial: true,
        ckpt_id: "t1" } as ChatMessage];
    await useChat.getState().open("A");
    expect(useChat.getState().messages.some((m) => m.partial === true))
      .toBe(false);
    release.A();
    await turn;
  });

  it("a regenerate left running in one chat cannot fold its take into another",
     async () => {
    server.A.messages = [asUser("go"), asAsst("A's discarded take")];
    h.streamChat.mockImplementation(async (sid: string) => {
      if (sid === "A") await new Promise<void>((r) => { release.A = r; });
    });
    await useChat.getState().open("A");
    const regen = useChat.getState().regenerate();
    await tick();
    await useChat.getState().open("B");
    await useChat.getState().send("carry on");
    // B ends in an assistant message, so a stray pendingVariant would be
    // folded into it and PUT to B's session
    const wrote = h.api.updateSession.mock.calls.filter((c) => c[0] === "B");
    expect(wrote).toEqual([]);
    expect(JSON.stringify(server.B.messages))
      .not.toContain("A's discarded take");
    release.A();
    await regen;
  });

  it("a macro finishing after you switch chats stays out of the other pane",
     async () => {
    h.runMacroStream.mockImplementation(
      async (sid: string, _body: unknown,
             onEvent: (ev: { event: string; data: unknown }) => void) => {
        onEvent({ event: "message", data: { delta: "macro output" } });
        await new Promise<void>((r) => { release[sid] = r; });
      });
    await useChat.getState().open("A");
    const macro = useChat.getState().runMacro("finish-chapter");
    await tick();
    await useChat.getState().open("B");
    server.A.messages = [...server.A.messages, asAsst("macro output")];
    release.A();
    await macro;
    expect(useChat.getState().currentId).toBe("B");
    expect(useChat.getState().messages).toEqual(server.B.messages);
  });
});

// A failed turn used to leave the screen exactly as if the model had chosen
// silence: the error lived on the streaming object, and the reload that ends
// every turn threw that object away tens of milliseconds after it appeared.
describe("store: a failed turn says so", () => {
  let server: Record<string, FakeSession>;

  beforeEach(() => {
    vi.clearAllMocks();
    useChat.setState(PRISTINE, true);
    server = { A: { id: "A", title: "t", messages: [asUser("hi")] } };
    h.api.listSessions.mockResolvedValue([]);
    h.api.getSession.mockImplementation(async (id: string) => {
      const s = server[id];
      if (!s) throw new Error("no such session");
      return { ...s, messages: [...s.messages] };
    });
    h.api.updateSession.mockResolvedValue({});
    h.api.createSession.mockResolvedValue({ id: "C", title: "New chat",
                                            messages: [] });
  });

  it("keeps the engine's reason on screen after the transcript reloads",
     async () => {
    h.streamChat.mockImplementation(
      async (_sid: string, _b: unknown,
             onEvent: (ev: { event: string; data: unknown }) => void) => {
        onEvent({ event: "error",
                  data: { message: "the engine is unloaded" } });
      });
    await useChat.getState().open("A");
    await useChat.getState().send("write");
    expect(useChat.getState().lastError).toMatch(/engine is unloaded/);
  });

  it("keeps a rejected turn's reason, and the message the server never saw",
     async () => {
    // the vision guard rejects with 400 BEFORE the user message is stored
    h.streamChat.mockRejectedValue(new Error("this model can't see images"));
    await useChat.getState().open("A");
    await useChat.getState().send("look at this");
    expect(useChat.getState().lastError).toMatch(/can't see images/);
    const last = useChat.getState().messages.slice(-1)[0];
    expect(last?.role).toBe("user");
    expect(last?.content).toBe("look at this");
  });

  it("a new turn clears the previous failure", async () => {
    h.streamChat.mockRejectedValueOnce(new Error("engine died"));
    await useChat.getState().open("A");
    await useChat.getState().send("one");
    expect(useChat.getState().lastError).toBe("engine died");
    h.streamChat.mockImplementation(async () => {});
    await useChat.getState().send("two");
    expect(useChat.getState().lastError).toBeNull();
  });

  it("a first send that cannot even create the chat reports and gives back "
     + "the message", async () => {
    h.api.createSession.mockRejectedValue(new Error("server replied 500"));
    const ok = await useChat.getState().send("a paragraph I typed");
    expect(ok).toBe(false);
    expect(useChat.getState().lastError).toMatch(/500/);
    expect(useChat.getState().currentId).toBeNull();
    expect(useChat.getState().messages).toEqual([]);
  });

  it("a session that will not open reports instead of failing silently",
     async () => {
    await useChat.getState().open("missing");
    expect(useChat.getState().lastError).toMatch(/no such session/);
    expect(useChat.getState().currentId).toBeNull();
  });
});

// The other half of the same defect: the reply you walked away from used to
// be discarded on arrival — every event dropped, nothing persisted server-side
// until the turn ends — so coming back showed a prompt with no answer.
describe("store: a turn you walk away from keeps going", () => {
  let server: Record<string, FakeSession>;
  let release: Record<string, () => void>;

  beforeEach(() => {
    vi.clearAllMocks();
    useChat.setState(PRISTINE, true);
    release = {};
    server = {
      A: { id: "A", title: "chapter one", messages: [asUser("open A")] },
      B: { id: "B", title: "chapter two", messages: [asUser("open B")] },
    };
    h.api.listSessions.mockResolvedValue([]);
    h.api.getSession.mockImplementation(async (id: string) => {
      const s = server[id];
      if (!s) throw new Error("no such session");
      return { ...s, messages: [...s.messages] };
    });
    h.api.updateSession.mockResolvedValue({});
    h.streamChat.mockImplementation(
      async (sid: string, _body: unknown,
             onEvent: (ev: { event: string; data: unknown }) => void) => {
        onEvent({ event: "message", data: { delta: `reply for ${sid}` } });
        await new Promise<void>((r) => { release[sid] = r; });
      });
  });

  it("renders in its own chat and nowhere else", async () => {
    await useChat.getState().open("A");
    const turn = useChat.getState().send("write more");
    await tick();
    expect(selectStreaming(useChat.getState())?.text).toBe("reply for A");
    await useChat.getState().open("B");
    expect(selectStreaming(useChat.getState())).toBeNull();
    await useChat.getState().open("A");
    // still generating, still visible, still A's
    expect(selectStreaming(useChat.getState())?.text).toBe("reply for A");
    release.A();
    await turn;
  });

  it("still counts as generating for the engine controls", async () => {
    await useChat.getState().open("A");
    const turn = useChat.getState().send("write more");
    await tick();
    await useChat.getState().open("B");
    expect(selectStreaming(useChat.getState())).toBeNull();
    expect(selectAnyStreaming(useChat.getState())).toBe(true);
    release.A();
    await turn;
    expect(selectAnyStreaming(useChat.getState())).toBe(false);
  });

  it("leaves no key behind when it ends", async () => {
    await useChat.getState().open("A");
    const turn = useChat.getState().send("write more");
    await tick();
    release.A();
    await turn;
    expect(useChat.getState().streams).toEqual({});
    expect(useChat.getState().aborts).toEqual({});
    expect(useChat.getState().pendingVariants).toEqual({});
  });

  it("is cancelled when the chat it belongs to is deleted", async () => {
    const signals: Record<string, AbortSignal> = {};
    h.streamChat.mockImplementation(
      async (sid: string, _b: unknown, _on: unknown, signal: AbortSignal) => {
        signals[sid] = signal;
        await new Promise<void>((_res, rej) => {
          signal.addEventListener("abort", () =>
            rej(Object.assign(new Error("aborted"), { name: "AbortError" })));
        });
      });
    h.api.deleteSession.mockResolvedValue({});
    await useChat.getState().open("A");
    const turn = useChat.getState().send("write more");
    await tick();
    await useChat.getState().open("B");
    await useChat.getState().deleteChat("A");
    expect(signals.A.aborted).toBe(true);
    await turn;
    expect(useChat.getState().currentId).toBe("B");
  });
});

describe("promptSurvived", () => {
  it("is false when the server never stored the prompt", () => {
    // the vision guard's 400 lands before the message is appended
    expect(promptSurvived([asUser("older")], "look at this")).toBe(false);
    expect(promptSurvived([], "look at this")).toBe(false);
  });

  it("is true when the reload came back with it", () => {
    expect(promptSurvived([asUser("older"), asUser("go")], "go")).toBe(true);
  });

  it("compares image messages by shape, not by reference", () => {
    const parts = [{ type: "text", text: "what is this" },
                   { type: "image_url", image_url: { url: "data:,x" } }];
    const stored = { role: "user", content: JSON.parse(JSON.stringify(parts)) };
    expect(promptSurvived([stored as ChatMessage],
                          parts as ChatMessage["content"])).toBe(true);
  });

  it("never counts a reply as the prompt", () => {
    expect(promptSurvived([asAsst("go")], "go")).toBe(false);
  });
});

describe("errText", () => {
  it("uses the message a thrown Error carries", () => {
    expect(errText(new Error("engine is unloaded"))).toBe("engine is unloaded");
  });

  it("never renders the word undefined", () => {
    expect(errText(undefined)).toBe("the request failed");
    expect(errText(new Error("   "))).toBe("the request failed");
  });

  it("keeps a plain string rejection", () => {
    expect(errText("network down")).toBe("network down");
  });
});

// AUDIT F11-1: the composer draft was component state, so it outlived the chat
// it was typed in — a paragraph written in "chapter one" and Entered after
// switching to "chapter two" was sent, and persisted, in the wrong chapter.
// The draft now lives in the store, keyed by session.
describe("drafts are keyed to the chat they were typed in", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    useChat.setState(PRISTINE, true);
  });

  it("writes the draft under the chat on screen", () => {
    useChat.setState({ currentId: "A" });
    useChat.getState().setDraft("half a paragraph");
    expect(useChat.getState().drafts).toEqual({ A: "half a paragraph" });
  });

  it("does not leak one chat's draft into another", () => {
    useChat.setState({ currentId: "A" });
    useChat.getState().setDraft("for A");
    useChat.setState({ currentId: "B" });
    expect(useChat.getState().drafts.B).toBeUndefined();
    expect(useChat.getState().drafts.A).toBe("for A");
  });

  it("puts a failed send back where it came from, not where you are now", () => {
    useChat.setState({ currentId: "A" });
    // the composer captures the session when the send starts, then the user
    // switches to B while it is in flight
    useChat.getState().setDraft("", "A");
    useChat.setState({ currentId: "B" });
    useChat.getState().setDraft("restore me", "A");
    expect(useChat.getState().drafts.A).toBe("restore me");
    expect(useChat.getState().drafts.B).toBeUndefined();
  });

  it("leaves no key behind for an emptied draft", () => {
    useChat.setState({ currentId: "A" });
    useChat.getState().setDraft("gone in a moment");
    useChat.getState().setDraft("");
    expect(useChat.getState().drafts).toEqual({});
  });
});


// --- R5-PERSIST: which events outlive the turn -------------------------------
//
// Goals, todos and plan mode outlive the turn that reported them, and the panel
// was drawn from the live turn only — so a reload lost a goal the agent was still
// working toward, and the panel silently disagreed with the agent.
//
// `durableFromEvent` is what picks the durable half out of the stream. It is a
// separate function from `applyEvent` because the two answer different questions:
// `applyEvent` is what is on screen NOW, this is what must survive the turn
// ending. The two deliberate omissions are the interesting part.
describe("durableFromEvent", () => {
  it("keeps a goal as the RAW payload", () => {
    // Not normalised here: `chat/goal.ts` stays the single place the two
    // backends' field names are reconciled, which is also what the server stores.
    const d = durableFromEvent({ event: "goal",
      data: { goalId: "g1", objective: "ship it", status: "active" } });
    expect(d).toEqual({ goal: { goalId: "g1", objective: "ship it",
                                status: "active" } });
  });

  it("stores a clear as null, so a reload cannot resurrect the goal", () => {
    // The tombstone has no objective, so a reload would normalise it and show
    // nothing — but only by accident. An explicit null is what the panel showed.
    expect(durableFromEvent({ event: "goal",
      data: { operation: "clear", cleared: true } })).toEqual({ goal: null });
  });

  it("keeps a todo list as the whole list, matching the wire", () => {
    const d = durableFromEvent({ event: "todos",
      data: { todos: [{ content: "one", status: "completed" }] } });
    expect(d).toEqual({ todos: [{ content: "one", status: "completed" }] });
  });

  it("tolerates a todos payload that is not a list", () => {
    expect(durableFromEvent({ event: "todos", data: { todos: "nope" } }))
      .toEqual({ todos: [] });
    expect(durableFromEvent({ event: "todos", data: {} })).toEqual({ todos: [] });
  });

  it("keeps plan mode as a boolean", () => {
    expect(durableFromEvent({ event: "plan_mode", data: { active: true } }))
      .toEqual({ plan_mode: true });
    expect(durableFromEvent({ event: "plan_mode", data: {} }))
      .toEqual({ plan_mode: false });
  });

  it("does NOT keep subagents, on purpose", () => {
    // A subagent row names a child process belonging to the turn that spawned it.
    // Restoring one after a reload would draw "running" for a child that is long
    // gone. The server makes the same decision, and both are pinned by a test so
    // that adding it later is a decision rather than an accident.
    expect(durableFromEvent({ event: "subagent",
      data: { event: "subagent.started", data: { childSessionId: "c1" } } }))
      .toBeNull();
  });

  it("does NOT keep usage, which describes a step and arrives every step", () => {
    expect(durableFromEvent({ event: "usage", data: { promptTokens: 5 } }))
      .toBeNull();
  });

  it("ignores everything else in the stream", () => {
    for (const ev of ["message", "tool", "notice", "meta", "housekeeping",
                      "masked", "compacted", "governance"]) {
      expect(durableFromEvent({ event: ev, data: {} })).toBeNull();
    }
  });
});


// --- R5-PERSIST: the durable state is per-chat and must be cleaned up ---------
describe("savedAgent is dropped with the chat", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    useChat.setState(PRISTINE, true);
  });

  it("does not outlive the session it describes", async () => {
    // Every other per-chat map (streams, aborts, pendingVariants, drafts) is
    // dropped on delete, and `savedAgent` was added without that — so a deleted
    // chat's goal stayed in the store. If an id were ever reused, the fresh
    // chat's panel would show the deleted one's goal with nothing to explain it.
    h.api.deleteSession.mockResolvedValue({});
    h.api.listSessions.mockResolvedValue([]);
    useChat.setState({
      savedAgent: { A: { goal: { objective: "ship it" }, plan_mode: true } },
    });
    await useChat.getState().deleteChat("A");
    expect(useChat.getState().savedAgent.A).toBeUndefined();
  });

  it("keeps another chat's saved state while dropping only the deleted one", async () => {
    // The cleanup is per id, not a wholesale reset — deleting one chat must not
    // blank the panel of the chat still on screen.
    h.api.deleteSession.mockResolvedValue({});
    h.api.listSessions.mockResolvedValue([]);
    useChat.setState({
      savedAgent: { A: { plan_mode: true }, B: { plan_mode: true } },
    });
    await useChat.getState().deleteChat("A");
    expect(useChat.getState().savedAgent.B).toEqual({ plan_mode: true });
  });
});

describe("savedAgent is keyed by chat, so a reload cannot cross the wires", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    useChat.setState(PRISTINE, true);
  });

  it("takes the stored state from the session it opens", async () => {
    h.api.getSession.mockResolvedValue({
      id: "A", title: "a", messages: [],
      agent_state: { goal: { objective: "ship it" }, plan_mode: true },
    });
    await useChat.getState().open("A");
    expect(useChat.getState().savedAgent.A).toEqual({
      goal: { objective: "ship it" }, plan_mode: true,
    });
  });

  it("gives a chat with no stored state an empty panel, not another's", async () => {
    // `agent_state` is absent on a chat that predates the field, so this must read
    // as "nothing to show" rather than throwing or inheriting.
    h.api.getSession.mockResolvedValue(
      { id: "B", title: "b", messages: [] });
    useChat.setState({ savedAgent: { A: { plan_mode: true } } });
    await useChat.getState().open("B");
    expect(useChat.getState().savedAgent.B).toEqual({});
    // A's state is untouched — switching chats must not discard it.
    expect(useChat.getState().savedAgent.A).toEqual({ plan_mode: true });
  });
});
