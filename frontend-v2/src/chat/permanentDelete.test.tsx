// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { SessionRail } from "./ChatSurface";
import { useChat } from "./chatStore";
import { DRAFT_KEY } from "./drafts";

// Owner request 2026-11-02: deleting a chat is permanent. The rail says so
// before it happens, nothing of the chat stays in this browser, and the
// server's receipt reaches the owner only when it has something to say — a
// copy Rigma could not remove.

function reply(status: number, body: unknown): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
    text: async () => JSON.stringify(body),
  } as unknown as Response;
}

function serve(left: string[]) {
  const calls: string[] = [];
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    calls.push(`${init?.method ?? "GET"} ${url}`);
    if (init?.method === "DELETE")
      return reply(200, { ok: true, removed: { chat: 1 }, left });
    return reply(200, []);
  }));
  return calls;
}

function seed() {
  useChat.setState({
    currentId: "s2",
    sessions: [
      { id: "s1", title: "chat one" },
      { id: "s2", title: "chat two" },
    ],
    drafts: { s1: "half a paragraph", s2: "another" },
    notice: null,
    lastError: null,
    streams: {},
  });
}

describe("a permanent delete", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    localStorage.clear();
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(() => {
    act(() => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("asks first, saying it is permanent and what it erases", async () => {
    const calls = serve([]);
    seed();
    const ask = vi.spyOn(window, "confirm").mockReturnValue(false);
    await act(async () => {
      root.render(<SessionRail />);
    });
    const del = container.querySelector<HTMLButtonElement>(
      '[aria-label="delete chat one"]');
    await act(async () => {
      del!.click();
    });
    expect(ask).toHaveBeenCalledTimes(1);
    const text = String(ask.mock.calls[0][0]);
    expect(text).toContain('"chat one"');
    expect(text).toMatch(/permanently/);
    expect(text).toMatch(/search history/);
    expect(text).toMatch(/cached engine state/);
    expect(text).toMatch(/undo snapshots/);
    expect(text).toMatch(/can't be undone/);
    expect(calls.some((c) => c.startsWith("DELETE"))).toBe(false);
  });

  it("removes the chat's draft from this browser", async () => {
    serve([]);
    seed();
    localStorage.setItem(DRAFT_KEY,
      JSON.stringify({ s1: "half a paragraph", s2: "another" }));
    await useChat.getState().deleteChat("s1");
    expect(JSON.parse(localStorage.getItem(DRAFT_KEY) ?? "{}"))
      .toEqual({ s2: "another" });
  });

  it("says nothing when everything went", async () => {
    serve([]);
    seed();
    await useChat.getState().deleteChat("s1");
    expect(useChat.getState().notice).toBeNull();
  });

  it("tells the owner what it could not remove", async () => {
    const note = "mcode keeps its own transcript of this chat (its session "
      + "s-1) in C:/r/mcode — remove it with mcode";
    serve([note]);
    seed();
    await useChat.getState().deleteChat("s1");
    expect(useChat.getState().notice).toContain(note);
  });
});
