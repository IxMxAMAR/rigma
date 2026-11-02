// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import ChatSurface from "./ChatSurface";
import { greeting } from "./Transcript";
import { emptyTurn, useChat, type ChatState } from "./chatStore";

// The lamp over the conversation is on while this chat is generating. The
// owner could not tell a long silent think from a dead turn (2026-10-23), so
// the signal has to follow BOTH ways a chat can be generating: a turn this tab
// started, and one the server is still running after a reload.

function seed(extra: Partial<ChatState> = {}) {
  useChat.setState({
    currentId: "s1", messages: [], streams: {}, aborts: {},
    remoteStreaming: {}, remoteStopRequested: {}, remoteStopTurn: {},
    sessions: [], savedAgent: {}, drafts: {}, lastError: null, notice: null,
    ...extra,
  });
}

let root: Root;
let host: HTMLDivElement;

async function mount() {
  host = document.createElement("div");
  document.body.appendChild(host);
  root = createRoot(host);
  await act(async () => root.render(<ChatSurface />));
}

const lampOn = () =>
  host.querySelector(".lamplight")?.hasAttribute("data-writing");

describe("the lamp follows the chat that is generating", () => {
  beforeEach(() => {
    Element.prototype.scrollIntoView = vi.fn();
    vi.stubGlobal("fetch", vi.fn(async () => ({
      ok: true, status: 200, json: async () => ({}), text: async () => "",
    })));
    // loadSessions runs on mount; keep the seeded state instead of a fetch.
    seed();
    useChat.setState({ loadSessions: async () => {} } as Partial<ChatState>);
  });
  afterEach(() => {
    act(() => root.unmount());
    host.remove();
    vi.unstubAllGlobals();
  });

  it("is at rest when nothing is generating", async () => {
    await mount();
    expect(lampOn()).toBe(false);
  });

  it("is on for a turn this tab started", async () => {
    seed({ streams: { s1: emptyTurn() } });
    await mount();
    expect(lampOn()).toBe(true);
  });

  it("is on for a turn the server is still running after a reload", async () => {
    seed({ remoteStreaming: { s1: true } });
    await mount();
    expect(lampOn()).toBe(true);
  });

  it("does not light for a different chat's turn", async () => {
    seed({ streams: { s2: emptyTurn() }, remoteStreaming: { s2: true } });
    await mount();
    expect(lampOn()).toBe(false);
  });
});

describe("greeting", () => {
  it("names the part of the day, and the small hours", () => {
    expect(greeting(8)).toBe("Good morning");
    expect(greeting(12)).toBe("Good afternoon");
    expect(greeting(19)).toBe("Good evening");
    expect(greeting(23)).toBe("Burning the midnight oil");
    expect(greeting(3)).toBe("Burning the midnight oil");
    expect(greeting(5)).toBe("Good morning");
  });
});
