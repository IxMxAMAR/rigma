// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useChat } from "./chat/chatStore";
import { useApp } from "./store";
import WorkspacePanel from "./WorkspacePanel";

// (REVIEW-2026-11 frontend-3, frontend-5) No @testing-library: react-dom/client,
// jsdom and `act`, as in the other component tests.

function reply(status: number, body: unknown): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
    text: async () => JSON.stringify(body),
  } as unknown as Response;
}

const tick = () => new Promise((r) => setTimeout(r, 0));

describe("the workspace panel", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean })
      .IS_REACT_ACT_ENVIRONMENT = true;
    useApp.setState({ workspacePath: "" });
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => { root.unmount(); });
    container.remove();
    vi.unstubAllGlobals();
    useChat.setState({ currentId: null });
  });

  it("does not save the typed path when the picker dialog blurs the input, and shows a failed pick",
     async () => {
    const posts: string[] = [];
    let answerPick: () => void = () => {};
    vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
      const u = String(url);
      if (init?.method === "POST") posts.push(u);
      if (u.endsWith("/workspace/pick")) {
        await new Promise<void>((r) => { answerPick = r; });
        return reply(503, { error: "the folder picker was not answered" });
      }
      return reply(200, { path: "D:\old", entries: [] });
    }));
    useChat.setState({ currentId: "A" });
    await act(async () => { root.render(<WorkspacePanel />); await tick(); });
    await act(async () => {
      container.querySelector<HTMLButtonElement>(
        '[aria-label="Set workspace folder"]')!.click();
    });
    const input = container.querySelector<HTMLInputElement>(
      '[aria-label="Workspace folder path"]')!;
    await act(async () => {
      container.querySelector<HTMLButtonElement>(
        '[aria-label="Browse for workspace folder"]')!.click();
      await tick();
    });
    // the Explorer dialog takes the foreground and the input loses focus
    await act(async () => { input.blur(); await tick(); });
    expect(posts.filter((u) => u === "/api/sessions/A")).toEqual([]);
    expect(container.querySelector('[aria-label="Workspace folder path"]'))
      .not.toBeNull();
    await act(async () => { answerPick(); await tick(); });
    expect(container.textContent).toContain("the folder picker was not answered");
  });

  it("keeps another chat's folder out of the header after a switch", async () => {
    let answerA: () => void = () => {};
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      const u = String(url);
      if (u === "/api/sessions/A/workspace") {
        await new Promise<void>((r) => { answerA = r; });
        return reply(200, { path: "D:\a", entries: [] });
      }
      return reply(200, { path: "D:\b", entries: [] });
    }));
    useChat.setState({ currentId: "A" });
    await act(async () => { root.render(<WorkspacePanel />); await tick(); });
    await act(async () => { useChat.setState({ currentId: "B" }); await tick(); });
    await act(async () => { answerA(); await tick(); });
    expect(useApp.getState().workspacePath).toBe("D:\b");
  });
});
