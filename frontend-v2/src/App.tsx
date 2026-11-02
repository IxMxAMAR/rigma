// The inverted-L shell (docs/design/UI-REWORK-PLAN.md): left sidebar =
// navigation, top header = context + telemetry, main canvas = the surface.
// Phase 1 ships the chrome; each later phase fills one canvas.
import { useEffect, useRef, useState } from "react";
import AutonomousSurface from "./autonomous/AutonomousSurface";
import { useChat } from "./chat/chatStore";
import {
  Copy as CopyIcon, External, NavAutonomous, NavChat, NavEngine, NavMemory,
  NavModels, NavSettings, NavSkills, NavWorkflows,
} from "./Icon";
import ChatSurface from "./chat/ChatSurface";
import EngineSurface from "./engine/EngineSurface";
import ErrorBoundary from "./ErrorBoundary";
import MemorySurface from "./memory/MemorySurface";
import ModelsSurface from "./models/ModelsSurface";
import SkillsSurface from "./skills/SkillsSurface";
import WorkflowsSurface from "./workflows/WorkflowsSurface";
import SettingsSurface from "./settings/SettingsSurface";
import Palette from "./Palette";
import WorkspacePanel from "./WorkspacePanel";
import { parseParamRanges } from "./lib/paramLimits";
import { tpsHint } from "./lib/telemetry";
import { pickWorkspace, saveWorkspace } from "./lib/workspace";
import { SURFACES, type Surface, useApp } from "./store";

const NAV_ICONS: Record<Surface, typeof NavChat> = {
  chat: NavChat,
  autonomous: NavAutonomous,
  models: NavModels,
  engine: NavEngine,
  memory: NavMemory,
  skills: NavSkills,
  workflows: NavWorkflows,
  settings: NavSettings,
};

function Sidebar() {
  const surface = useApp((s) => s.surface);
  const setSurface = useApp((s) => s.setSurface);
  const width = useApp((s) => s.sidebarWidth);
  const setWidth = useApp((s) => s.setSidebarWidth);
  return (
    <nav
      className="relative shrink-0 bg-panel flex flex-col py-3"
      style={{ width }}
      aria-label="Primary"
    >
      <div
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize sidebar"
        title="drag to resize"
        className="absolute right-0 top-0 h-full w-1.5 cursor-col-resize hover:bg-white/10"
        onPointerDown={(e) => {
          (e.target as HTMLElement).setPointerCapture(e.pointerId);
        }}
        onPointerMove={(e) => {
          if (e.buttons === 1) setWidth(e.clientX);
        }}
      />
      <div className="flex items-center gap-2 px-4 pt-1 pb-4">
        <span className="w-2 h-2 rounded-full bg-amber shadow-[0_0_10px_2px_rgb(235_179_102/0.45)]"
              aria-hidden="true" />
        <span className="font-display font-semibold text-[19px] leading-none text-primary">
          Rigma
        </span>
      </div>
      <ul className="flex flex-col gap-0.5 px-2">
        {SURFACES.map((s) => {
          const NavIcon = NAV_ICONS[s.id];
          const active = surface === s.id;
          return (
            <li key={s.id}>
              <button
                onClick={() => setSurface(s.id)}
                aria-current={active ? "page" : undefined}
                className={`w-full flex items-center gap-2.5 text-left px-3 py-1.5 rounded-lg text-[13.5px] active:scale-[0.98] ${
                  active
                    ? "bg-surface text-primary"
                    : "text-secondary hover:bg-white/5 hover:text-primary"
                }`}
              >
                <NavIcon className={active ? "text-amber" : "text-muted"} />
                {s.label}
              </button>
            </li>
          );
        })}
      </ul>
      <WorkspacePanel />
      <div className="mt-auto flex flex-col gap-1 px-4 pt-3 text-muted text-[12px]">
        <button
          className="flex items-center justify-between hover:text-secondary"
          onClick={() => useApp.getState().setPalette(true)}
        >
          commands
          <kbd className="font-mono text-[11px] rounded-sm bg-surface px-1.5 py-px text-secondary">
            Ctrl K
          </kbd>
        </button>
        <a href="/rizz" className="hover:text-secondary">
          legacy ui
        </a>
      </div>
    </nav>
  );
}

/** A10: the server's reason a workspace path was not saved.
 *
 *  Its own component, and exported, because the header holds the refusal as
 *  local state — so `renderToStaticMarkup(<Header/>)` can never reach it (it
 *  renders initial state once). Split out, the markup is assertable directly,
 *  and the wiring from the refused save to this line is pinned separately by
 *  the jsdom test in `App.test.tsx`. */
export function WsAlert({ error }: { error: string }) {
  return (
    <span
      role="alert"
      title={error}
      className="min-w-0 truncate text-[11px] text-red"
    >
      {error}
    </span>
  );
}

export function Header() {
  const surface = useApp((s) => s.surface);
  const server = useApp((s) => s.server);
  const workspacePath = useApp((s) => s.workspacePath);
  const label = SURFACES.find((s) => s.id === surface)?.label ?? "";
  const currentId = useChat((s) => s.currentId);
  const [copied, setCopied] = useState(false);
  const [editingWs, setEditingWs] = useState(false);
  const [wsErr, setWsErr] = useState<string | null>(null);
  const setWorkspacePath = useApp((s) => s.setWorkspacePath);
  // (REVIEW-2026-11 frontend-3) the picker dialog blurs the input; that blur must
  // not save the half-typed path while the dialog is open.
  const pickingWs = useRef(false);
  const saveWs = async (raw: string) => {
    setEditingWs(false);
    setWsErr(null);
    const v = raw.trim();
    if (v === workspacePath || !currentId) return;
    // The path is written to the store ONLY when the server accepted it.
    // Setting it optimistically is how the header came to show a working
    // directory the session was not using, with the failure swallowed (A10).
    const res = await saveWorkspace(currentId, v);
    // (REVIEW-2026-11 frontend-5) the answer may outlive the chat it was for
    if (useChat.getState().currentId !== currentId) return;
    if (res.ok) setWorkspacePath(v);
    else setWsErr(res.error);
  };
  // Same picker as the sidebar (owner request 2026-10-05): Explorer instead of
  // typing a path from memory. A cancel changes nothing.
  const browseWs = async () => {
    if (!currentId) return;
    setWsErr(null);
    pickingWs.current = true;
    const r = await pickWorkspace(currentId, workspacePath)
      .finally(() => { pickingWs.current = false; });
    if (!r.ok) { setWsErr(r.error); return; }
    if (!r.path) return;
    setEditingWs(false);
    await saveWs(r.path);
  };
  return (
    <header className="h-12 shrink-0 flex items-center gap-4 px-5 bg-panel">
      <h1 className="font-display text-[16px] font-semibold shrink-0">{label}</h1>
      {surface === "chat" && currentId && (
        <span className="flex items-center gap-1.5 min-w-0 max-w-[44%]">
          {editingWs ? (
            <>
              <input
                autoFocus
                defaultValue={workspacePath}
                placeholder="D:\Writing"
                aria-label="Workspace folder path"
                onKeyDown={(e) => {
                  if (e.key === "Escape") setEditingWs(false);
                  if (e.key === "Enter")
                    void saveWs((e.target as HTMLInputElement).value);
                }}
                onBlur={(e) => { if (!pickingWs.current) void saveWs(e.target.value); }}
                className="min-w-[220px] rounded-md bg-surface px-2 py-0.5 font-mono text-[11.5px] outline-none placeholder:text-muted"
              />
              {/* onMouseDown preventsDefault: otherwise the input's blur fires
                  saveWs with the half-typed path before the dialog opens. */}
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => void browseWs()}
                aria-label="Browse for workspace folder"
                title="pick a folder in Explorer"
                className="rounded-md bg-surface px-2 py-0.5 font-mono text-[11px] text-muted hover:text-secondary shrink-0"
              >
                Browse…
              </button>
            </>
          ) : (
            <button
              onClick={() => setEditingWs(true)}
              title={(workspacePath || "no workspace") + "  (click to edit)"}
              aria-label="Edit workspace path"
              dir="rtl"
              className="font-mono text-[11.5px] text-muted hover:text-secondary truncate min-w-0"
            >
              {workspacePath ? "‎" + workspacePath : "set workspace…"}
            </button>
          )}
          {workspacePath && !editingWs && (
            <>
              <button
                onClick={() => {
                  void navigator.clipboard.writeText(workspacePath).then(() => {
                    setCopied(true);
                    window.setTimeout(() => setCopied(false), 1200);
                  });
                }}
                aria-label="Copy workspace path"
                title={copied ? "copied!" : "copy path"}
                className="shrink-0 text-muted hover:text-secondary"
              >
                {copied ? <span className="font-mono text-[11px] text-moss">✓</span> : <CopyIcon />}
              </button>
              <button
                onClick={() => {
                  void fetch(`/api/sessions/${currentId}/workspace/open`,
                             { method: "POST" });
                }}
                aria-label="Open workspace in file manager"
                title="open in Explorer"
                className="shrink-0 text-muted hover:text-amber"
              >
                <External />
              </button>
            </>
          )}
          {/* The server's reason the path was not saved. Without it a refused
              save was indistinguishable from a saved one (A10). */}
          {wsErr && <WsAlert error={wsErr} />}
        </span>
      )}
      <div className="ml-auto flex items-center gap-4 font-mono text-[12px]">
        {server ? (
          <>
            <span className="text-secondary">{server.model}</span>
            {server.tps != null && (
              // The comparison lives on the number: "is 38 tok/s good here?" is
              // the question a bare rate raises, and the Engine page answers it.
              <span className="text-amber"
                    title={tpsHint(server.tps, server.expectedTg)}>
                {server.tps.toFixed(1)} tok/s
              </span>
            )}
            {/* The dot is the only always-visible health signal, so make it
                actionable: it opens the page that can explain and fix it. */}
            <button
              onClick={() => useApp.getState().setSurface("engine")}
              aria-label={server.healthy
                ? "engine healthy — open the Engine page"
                : "engine down — open the Engine page to see why"}
              title={server.healthy
                ? "engine healthy — open the Engine page"
                : "engine down — open the Engine page to see why"}
              className="inline-flex items-center"
            >
              <span
                className={`inline-block w-2 h-2 rounded-full ${
                  server.healthy ? "bg-moss" : "bg-red"
                }`}
              />
            </button>
          </>
        ) : (
          <span className="text-muted">connecting…</span>
        )}
      </div>
    </header>
  );
}

function Canvas() {
  const surface = useApp((s) => s.surface);
  const meta = SURFACES.find((s) => s.id === surface);
  if (surface === "chat") return <ChatSurface />;
  if (surface === "engine") return <EngineSurface />;
  if (surface === "models") return <ModelsSurface />;
  if (surface === "autonomous") return <AutonomousSurface />;
  if (surface === "memory") return <MemorySurface />;
  if (surface === "skills") return <SkillsSurface />;
  if (surface === "workflows") return <WorkflowsSurface />;
  if (surface === "settings") return <SettingsSurface />;
  // Remaining surfaces: a deliberate, designed empty state each —
  // CONSTITUTION §7: "an empty screen is an invitation to act", never blank.
  return (
    <main className="flex-1 overflow-y-auto bg-canvas flex items-center justify-center">
      <div className="text-center max-w-[380px] px-6">
        <div className="font-display text-[17px] text-primary mb-2">
          {meta?.label}
        </div>
        <p className="text-secondary text-[13.5px]">
          {meta?.hint}. This surface arrives in a later phase — the legacy UI
          at{" "}
          <a href="/rizz" className="text-amber hover:underline">
            /rizz
          </a>{" "}
          keeps full functionality until parity.
        </p>
      </div>
    </main>
  );
}

export default function App() {
  const setServer = useApp((s) => s.setServer);
  const surface = useApp((s) => s.surface);
  useEffect(() => {
    let alive = true;
    const poll = async () => {
      try {
        const r = await fetch("/api/server");
        const d = await r.json();
        if (alive)
          setServer({
            model: d.model ?? "",
            quant: d.quant ?? "",
            tps: d.last_tg ?? d.tps ?? null,
            expectedTg: d.expected_tg ?? null,
            healthy: !d.unloaded && !!d.model,
            ctx: d.ctx ?? 0,
            paramRanges: parseParamRanges(d.param_ranges),
          });
      } catch {
        if (alive) setServer(null);
      }
    };
    poll();
    const t = setInterval(poll, 5000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [setServer]);

  return (
    <div className="h-full flex overflow-hidden">
      <Sidebar />
      <div className="flex-1 flex flex-col min-w-0 min-h-0">
        <Header />
        {/* AUDIT F11-3: keyed by surface, so switching screens clears a crash
            and one bad surface can never take the whole shell down. */}
        <ErrorBoundary
          key={surface}
          onReset={() => useApp.getState().setSurface("chat")}
        >
          <Canvas />
        </ErrorBoundary>
      </div>
      <Palette />
    </div>
  );
}
