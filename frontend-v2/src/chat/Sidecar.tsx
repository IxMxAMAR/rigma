// Right sidecar for the chat surface: grounding, sampling, system prompt.
// Collapsible; state persists to the session via the existing PATCH API.
import { useCallback, useEffect, useRef, useState } from "react";
import InlineError from "../InlineError";
import { api, type HarnessInfo } from "../lib/api";
import { permissionTrap } from "./commands";
import ControlPanel from "./ControlPanel";
import HarnessFacts from "./HarnessFacts";
import {
  createDraft,
  deleteMethod,
  exportUrl,
  importMethod,
  listMethods,
  type Method,
} from "../lib/methods";
import { engineApi, engineLabel, type ServerInfo } from "../lib/engineApi";
import { responseError } from "../lib/listFetch";
import { clampParam, rangeFor } from "../lib/paramLimits";
import { useApp } from "../store";
import MethodBuilder from "./MethodBuilder";
import LaunchDefaultsDialog from "../models/LaunchDefaultsDialog";
import { KV_TYPES } from "../models/launchDefaults";
import { errText, selectAnyStreaming, useChat } from "./chatStore";
import { GRANTS, NO_GRANTS, readGrants,
         type GrantKey, type Grants } from "./grants";

const CTX_STEPS = [8192, 16384, 32768, 65536, 131072, 262144];

/** Engine settings, in the panel where they are actually needed.
 *
 * These were only on the Engine page, which is a different screen from the
 * chat whose context window they set — and the sampling card sat next to a
 * note telling you to go there. They live here now, but under their own
 * heading and their own warning, because they are NOT per-chat: one engine
 * serves every session, and each of these stops it and starts it again.
 */
/** Exported so a test can read the launch-defaults tooltip without mounting the
 *  whole panel (the same reason `SamplingCard` and `MethodCard` are). */
export function EngineCard() {
  const [srv, setSrv] = useState<ServerInfo | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  // AUDIT F1: docs/audit-2026-09-04-full.md — one engine serves every chat,
  // so a relaunch has to wait for ANY reply in flight, not just this pane's.
  const anyStreaming = useChat(selectAnyStreaming);
  // Staged, not applied. Every control used to relaunch the engine the instant
  // it changed, so reaching a config that differs in context AND cache cost two
  // full reloads of a 13GB model to get to one setup (owner, 2026-08-19). The
  // endpoint has always accepted all three together; only the UI insisted on
  // one at a time.
  const [want, setWant] = useState<{ctx?: number; kv?: string;
                                    vision?: boolean; backend?: string}>({});
  // D2: the launch-defaults dialog, seeded from the running configuration.
  const [showDefaults, setShowDefaults] = useState(false);

  const load = useCallback(() => {
    engineApi.server().then(setSrv).catch(() => setSrv(null));
  }, []);
  useEffect(() => { load(); }, [load]);

  if (!srv || srv.unloaded) return null;

  const apply = async (what: string, o: {
    ctx?: number; kv?: string; vision?: boolean; backend?: string;
  }) => {
    if (anyStreaming) {
      setErr("a reply is still generating — stop it first, or wait: "
             + "relaunching now would cut it off mid-sentence.");
      return;
    }
    const ctx = o.ctx ?? srv.ctx ?? 0;
    if (!window.confirm(
      `${what}\n\nThis RESTARTS the engine:\n` +
      "  • the model unloads and reloads — tens of seconds on a large quant\n" +
      "  • every chat is served by this one engine, not just this one\n" +
      "  • your conversations are on disk and are NOT lost\n" +
      "  • a setting that doesn't fit will fail the launch, and Rigma says " +
      "so rather than starting something you didn't ask for\n\nGo ahead?")) {
      return;
    }
    setBusy(what);
    setErr(null);
    try {
      await engineApi.relaunchWith({ ctx, kv: o.kv, vision: o.vision,
                                    backend: o.backend });
      setWant({});          // applied — stop showing it as pending
    } catch (e) {
      setErr((e as Error).message);
    }
    setBusy(null);
    load();
  };

  const row = "flex items-center gap-2 text-[12.5px]";
  const label = "w-24 text-secondary";
  const input = "flex-1 rounded-md bg-surface px-2 py-1 text-[12.5px] outline-none disabled:opacity-40";
  const native = srv.native_ctx || 262144;

  return (
    <section className="rounded-lg bg-panel p-3 flex flex-col gap-1.5">
      <h3 className="section-title">
        engine — affects every chat
      </h3>

      <label className={row} title="The context window: how much of the
conversation the model can see. Bigger windows cost VRAM, which competes with
the model's own weights.">
        <span className={label}>context</span>
        <select className={input} value={String(want.ctx ?? srv.ctx ?? "")}
                disabled={!!busy}
                aria-label="Context window"
                onChange={(e) =>
                  setWant((w) => ({ ...w, ctx: Number(e.target.value) }))}>
          {CTX_STEPS.filter((c) => c <= native).concat(
            srv.ctx && !CTX_STEPS.includes(srv.ctx) ? [srv.ctx] : [])
            .sort((a, b) => a - b)
            .map((c) => (
              <option key={c} value={c}>{Math.round(c / 1024)}K</option>
            ))}
        </select>
      </label>

      <label className={row} title="KV cache precision. Halving it roughly
doubles the context that fits, but cache error is written per token and every
later token attends over it, so it compounds over a long conversation.">
        <span className={label}>kv cache</span>
        <select className={input} value={want.kv ?? (srv.kv_cache || "")}
                disabled={!!busy}
                aria-label="KV cache precision"
                onChange={(e) => setWant((w) => ({ ...w, kv: e.target.value }))}>
          {!srv.kv_cache && <option value="">auto</option>}
          {KV_TYPES.map((k) => <option key={k} value={k}>{k}</option>)}
        </select>
      </label>

      {srv.vram?.pressured && srv.vram.desktop_mb != null && (
        <div className="rounded-md bg-amber/10 px-2.5 py-1.5 text-[11.5px] leading-snug"
             title={"Windows does not refuse a VRAM allocation it cannot fit — "
                    + "it pages the difference to system RAM, where every token "
                    + "has to cross PCIe to reach it. llama.cpp still reports "
                    + "every layer as being on the GPU, because the driver said "
                    + "yes."}>
          <span className="text-amber font-semibold">
            other apps hold {(srv.vram.desktop_mb / 1024).toFixed(1)} GB of VRAM
          </span>
          <span className="text-secondary">
            {" — leaving "}{(srv.vram.usable_mb / 1024).toFixed(1)} GB of{" "}
            {(srv.vram.total_mb / 1024).toFixed(1)} GB for the model. Closing a
            browser is often the fastest speed-up available.
          </span>
        </div>
      )}

      {(srv.backends?.length ?? 0) > 1 && (
        <label className={row} title="Which compute backend llama.cpp runs on.
The GPU's table row has always listed more than one; Rigma simply took the
first. Which is fastest depends on the model's shape, so this is a question to
measure rather than assume.">
          <span className={label}>backend</span>
          <select className={input}
                  value={want.backend ?? (srv.backend || "")}
                  disabled={!!busy}
                  aria-label="Compute backend"
                  onChange={(e) =>
                    setWant((w) => ({ ...w, backend: e.target.value }))}>
            {(srv.backends ?? []).filter((b) => b.buildable).map((b) => (
              <option key={b.name} value={b.name}>
                {b.name}{b.ready ? "" : "  (downloads ~1.2GB)"}
              </option>
            ))}
          </select>
        </label>
      )}

      {/* R3-VLLM-4: the ENGINE is a different axis from `backend` above, and it is
          READ-ONLY here on purpose. The engine is chosen when Rigma starts
          (`rigma up --engine …`) because switching it means stopping one server
          and starting another with different weights and different fit
          arithmetic — a control in this panel would imply a hot swap that does
          not exist. What the panel owes the user is the TRUTH about what is
          serving, which is what the badge below says. */}
      {(() => {
        const eng = engineLabel(srv);
        if (!eng) return null;      // the record does not say; say nothing
        return (
          <div className={row}
               title={"The engine runtime serving this session. It is fixed for "
                      + "the life of the process: changing it means `rigma up "
                      + "--engine llamacpp|vllm`, because the two engines load "
                      + "different weight formats and do their own memory "
                      + "arithmetic."
                      + (eng.warn
                         ? " NOTE: this machine's own capability report says this "
                           + "engine is unavailable — that is worth investigating."
                         : "")}>
            <span className={label}>engine</span>
            <span className={eng.warn ? "text-amber" : "text-secondary"}>
              {eng.name}
              {eng.warn && "  (reported unavailable here)"}
            </span>
          </div>
        );
      })()}

      {(want.ctx !== undefined || want.kv !== undefined
        || want.vision !== undefined || want.backend !== undefined) && (
        <button
          disabled={!!busy}
          onClick={() => {
            const bits = [
              want.ctx !== undefined ? `context → ${Math.round(want.ctx / 1024)}K` : "",
              want.kv !== undefined ? `kv → ${want.kv || "auto"}` : "",
              want.vision !== undefined ? (want.vision ? "vision on" : "vision off") : "",
              want.backend !== undefined ? `backend → ${want.backend}` : "",
            ].filter(Boolean);
            void apply(bits.join(", "), {
              ctx: want.ctx, kv: want.kv, vision: want.vision,
              backend: want.backend,
            });
          }}
          className="mt-1 rounded-md bg-amber/15 text-amber px-2.5 py-1 text-[12px] font-semibold disabled:opacity-40"
          title={"Applies everything you changed in ONE relaunch. Changing "
                 + "these one at a time used to reload the model once per "
                 + "setting."}
        >
          {busy ? "relaunching…" : "apply — one relaunch"}
        </button>
      )}

      {srv.model && (
        <button
          disabled={!!busy}
          onClick={() => setShowDefaults(true)}
          className="mt-0.5 rounded-md px-2.5 py-1 text-[11.5px] text-muted hover:text-amber text-left disabled:opacity-40"
          title={"How this model comes up when it is loaded without an explicit "
                 + "setting. The dialog prefills fields the stored launch leaves "
                 + "UNSET from the running configuration, so it is how you "
                 + "remember what you just relaunched with — a field that is "
                 + "already pinned is shown as stored, never overwritten by the "
                 + "running config. It can also pin the quant and the compute "
                 + "backend, which the one-click version could not. The "
                 + "resolver's guess is not always the fast one: on this "
                 + "hardware the gap between configurations of the same model "
                 + "has measured 4x."}
        >
          launch defaults…
        </button>
      )}
      {srv.has_mmproj && (
        <label className={row} title="The vision projector is loaded with the
weights and cannot be offloaded, so it costs VRAM for the whole session whether
or not you ever send an image. Turning it off frees that VRAM for context —
often the single biggest context lever a vision model has.">
          <span className={label}>vision</span>
          <span className="flex-1 flex items-center gap-2">
            <input type="checkbox" className="accent-amber"
                   disabled={!!busy}
                   checked={want.vision ?? !srv.no_vision}
                   onChange={(e) =>
                     setWant((w) => ({ ...w, vision: e.target.checked }))} />
            <span className="text-muted font-mono text-[11px]">
              {srv.no_vision ? "text-only — projector not loaded"
                : "images enabled"}
            </span>
          </span>
        </label>
      )}

      {busy && (
        <p className="font-mono text-[11.5px] text-amber">
          {busy} — relaunching the engine…
        </p>
      )}
      {err && (
        <div className="rounded-md bg-red/10 text-red px-2.5 py-1.5 font-mono text-[11.5px]">
          {err}
        </div>
      )}
      <p className="text-muted text-[11.5px] leading-snug">
        Each of these restarts the engine. Chats are on disk and survive it; a
        reply in progress does not. See every quant's context and VRAM budget
        on the <span className="text-secondary">Models</span> page.
      </p>
      {/* D2: one defaults write path. The old button POSTed `{ctx, kv, vision}`
          itself — which silently dropped `backend`, the one field the route
          had just learned to accept — so it now opens the same dialog the
          Models page uses, seeded from what is running. */}
      {showDefaults && srv.model && (
        <LaunchDefaultsDialog
          slug={srv.model}
          open
          seed={{
            ctx: String(want.ctx ?? srv.ctx ?? ""),
            kv: want.kv ?? srv.kv_cache ?? "",
            vision: (want.vision ?? !srv.no_vision) ? "on" : "off",
            backend: want.backend ?? srv.backend ?? "",
          }}
          onClose={() => setShowDefaults(false)}
          onSaved={() => { setShowDefaults(false); load(); }}
        />
      )}
    </section>
  );
}

interface RagStatus {
  running: boolean;
  sources: string[];
  indexing: boolean;
  error: string;
}

interface RagCandidate {
  path: string;
  kind: string;
  file_count: number;
  why: string;
}

/** Exported so a render test can reach the OD-3 rebuild control without
 *  mounting the whole sidecar (the same reason `EngineCard`, `SamplingCard` and
 *  `MethodCard` are exported). */
export function GroundingCard() {
  const currentId = useChat((s) => s.currentId);
  // R3-UI-1: the Grounded toggle writes to a chat, so it needs the same
  // create-on-demand path the rest of the panel uses.
  const ensureSession = useChat((s) => s.ensureSession);
  const [status, setStatus] = useState<RagStatus | null>(null);
  const [grounded, setGrounded] = useState(false);
  const [path, setPath] = useState("");
  const [suggestions, setSuggestions] = useState<RagCandidate[]>([]);
  const [adding, setAdding] = useState<string | null>(null);
  const [removeErr, setRemoveErr] = useState<string | null>(null);
  const [addErr, setAddErr] = useState<string | null>(null);
  // OD-3 option 2: the rebuild control's own state. A refused rebuild reports
  // through the same `role="alert"` channel as `addErr`/`removeErr`; `rebuildMsg`
  // is the local acknowledgement that the 202 landed.
  const [rebuilding, setRebuilding] = useState(false);
  const [rebuildErr, setRebuildErr] = useState<string | null>(null);
  const [rebuildMsg, setRebuildMsg] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const r = await fetch("/api/rag/status");
      setStatus((await r.json()) as RagStatus);
    } catch {
      // AUDIT F48: keep the last known status rather than clearing it. Setting
      // null makes `status?.indexing` undefined, which tears down the 2 s poll
      // below — so one dropped fetch during an ingest permanently froze the
      // card on "indexing…", which is the exact failure the poll was added to
      // fix. A transient fetch failure is not evidence the ingest ended.
      setStatus((prev) => prev);
    }
  }, []);

  const loadSuggestions = useCallback(async () => {
    try {
      const r = await fetch("/api/rag/discover");
      const d = (await r.json()) as { candidates?: RagCandidate[] };
      setSuggestions(d.candidates ?? []);
    } catch {
      setSuggestions([]);       // the text box below still works
    }
  }, []);

  const addFolder = useCallback(async (folder: string) => {
    setAdding(folder);
    setAddErr(null);
    try {
      const r = await fetch("/api/rag/sources", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ path: folder }),
      });
      // R3-UI-2: `r.ok` was never examined. The server answers 400 with
      // `path does not exist: X` for a typo'd or missing folder, and that
      // sentence was thrown away — the card then re-rendered from
      // /api/rag/status, whose `error` is the INGEST error (empty here), so a
      // refused path still read "no folders indexed" and looked like a dead
      // button. The comment claimed the status line reported this; it does not,
      // because a rejected add never becomes an ingest error.
      if (!r.ok) setAddErr(await responseError(r));
    } catch (e) {
      setAddErr((e as Error).message || "could not add that folder");
    } finally {
      setAdding(null);
    }
    void refresh();
    void loadSuggestions();     // drop the one just added from the offers
  }, [refresh, loadSuggestions]);

  const rebuildIndex = useCallback(async () => {
    setRebuildErr(null);
    setRebuildMsg(null);
    setRebuilding(true);
    try {
      const r = await fetch("/api/rag/reindex", { method: "POST" });
      // The `r.ok` check `addFolder` needed (R3-UI-2) applies here for the same
      // reason: 409 (an ingest is already running) and 400 (raggity is not
      // installed) both carry the server's own sentence, and dropping it would
      // leave the button looking like it started a rebuild that is not running.
      if (!r.ok) {
        setRebuildErr(await responseError(r));
        return;
      }
      // 202 {indexing: true}: start the existing 2 s poll now rather than waiting
      // for the next status read to notice the ingest.
      const d = (await r.json().catch(() => null)) as { indexing?: boolean } | null;
      if (d?.indexing) {
        setStatus((prev) => (prev ? { ...prev, indexing: true } : prev));
      }
      setRebuildMsg("rebuild started");
      void refresh();
    } catch (e) {
      setRebuildErr((e as Error).message || "could not rebuild the index");
    } finally {
      setRebuilding(false);
    }
  }, [refresh]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // Only look when there is nothing indexed yet — that is the state the
  // suggestions exist for, and it keeps a disk scan off the panel for anyone
  // who has already set this up.
  //
  // The ref matters: `status` is a fresh object on every poll, and the poll
  // runs every two seconds while an ingest is going. Depending on `status`
  // alone would have fired a disk scan on each one.
  const lookedForFolders = useRef(false);
  useEffect(() => {
    if (!status || status.sources.length || lookedForFolders.current) return;
    lookedForFolders.current = true;
    void loadSuggestions();
  }, [status, loadSuggestions]);

  // AUDIT F48: docs/audit-2026-09-04-full.md — the card used to read the
  // status exactly twice (mount, and after the POST), so an ingest that
  // finished — or failed — after that left "indexing…" on screen for as long
  // as the panel stayed open. Same 2 s beat the v1 UI used.
  useEffect(() => {
    if (!status?.indexing) return;
    const t = window.setInterval(() => void refresh(), 2000);
    return () => window.clearInterval(t);
  }, [status?.indexing, refresh]);

  useEffect(() => {
    if (!currentId) return;
    api.getSession(currentId).then((s) => setGrounded(!!s.use_rag)).catch(() => {});
  }, [currentId]);

  const toggle = async () => {
    // R3-UI-1: this checkbox renders with no chat open, so `if (!currentId)
    // return` made it a switch that visibly flipped and saved nothing.
    const sid = await ensureSession();
    if (!sid) return;
    const next = !grounded;
    setGrounded(next);
    try {
      await api.updateSession(sid, { use_rag: next });
    } catch {
      setGrounded(!next);
    }
  };

  return (
    <section className="rounded-lg bg-panel p-3">
      <label className="flex items-center gap-2 cursor-pointer">
        <span
          className={`w-2 h-2 rounded-full ${status?.running ? "bg-moss" : "bg-float"}`}
        />
        <span className="flex-1 text-[13px]">Grounded chat</span>
        <input type="checkbox" checked={grounded} onChange={() => void toggle()}
               className="accent-[#8fb573]" aria-label="Ground this chat" />
      </label>
      <p className="text-[11.5px] text-muted mt-1">
        model reads your documents as it talks
      </p>
      <ul className="mt-2 flex flex-col gap-1">
        {(status?.sources ?? []).map((src) => (
          <li key={src} className="group flex items-center gap-1.5 font-mono text-[11.5px] text-secondary">
            <span className="flex-1 truncate" dir="rtl" title={src}>{src}</span>
            <button
              // Keyboard reachable: opacity hides it but keeps it in the tab
              // order, and focus-within makes it visible when it takes focus.
              className="opacity-0 group-hover:opacity-100 focus-within:opacity-100 text-muted hover:text-red px-1"
              aria-label={`stop indexing ${src}`}
              onClick={async () => {
                setRemoveErr(null);
                // AUDIT F11-4: this ignored r.ok and refreshed, so a refused
                // removal looked exactly like one that worked.
                const r = await fetch("/api/rag/sources", {
                  method: "DELETE",
                  headers: { "content-type": "application/json" },
                  body: JSON.stringify({ path: src }),
                }).catch(() => null);
                if (!r || !r.ok) {
                  setRemoveErr(r ? await responseError(r)
                                 : "the request failed — is Rigma still up?");
                  return;
                }
                void refresh();
              }}
            >
              ×
            </button>
          </li>
        ))}
      </ul>
      {removeErr && (
        <p role="alert" className="font-mono text-[11px] text-red mt-1">
          {removeErr}
        </p>
      )}
      {/* R3-UI-2: a refused add, said out loud. Without this the server's
          "path does not exist: X" never reached the screen. */}
      {addErr && (
        <p role="alert" className="font-mono text-[11px] text-red mt-1">
          {addErr}
        </p>
      )}
      {/* Folders raggity found, offered as one click each. The text box below
          stays: this is a suggestion, not a replacement, and a folder nobody
          guessed still has to be reachable. Nothing is indexed until clicked. */}
      {suggestions.length > 0 && (
        <div className="mt-2">
          <div className="text-[11px] text-muted mb-1">found on this machine</div>
          <ul className="flex flex-col gap-1">
            {suggestions.map((c) => (
              <li key={c.path}>
                <button
                  type="button"
                  disabled={adding === c.path}
                  onClick={() => void addFolder(c.path)}
                  title={c.path}
                  className="w-full text-left rounded-md bg-surface hover:bg-float
                             disabled:opacity-50 px-2 py-1"
                >
                  <span className="block font-mono text-[12px] truncate">
                    + {c.path}
                  </span>
                  <span className="block text-[11px] text-muted truncate">
                    {c.why}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
      <form
        className="mt-2 flex gap-1.5"
        onSubmit={async (e) => {
          e.preventDefault();
          if (!path.trim()) return;
          await addFolder(path.trim());
          setPath("");
        }}
      >
        <input
          value={path}
          onChange={(e) => setPath(e.target.value)}
          placeholder="add folder…"
          aria-label="Folder to index"
          className="flex-1 min-w-0 rounded-md bg-surface px-2 py-1 font-mono text-[12px] outline-none placeholder:text-muted"
        />
        <button className="rounded-md bg-surface hover:bg-float px-2 text-[13px]">+</button>
      </form>
      {/* OD-3 option 2 (accepted). The credential-`exclude` denylist (R3-11 /
          R3-17) applies to NEW indexing only, so an index built before it can
          still hold whatever the walk read then — `.env`, `.ssh/id_rsa`, browser
          cookie DBs. Rebuilding is the fix, but it re-reads the owner's
          documents, so this is deliberately owner-triggered and NEVER automatic
          (§0.8): the decision stays with the person whose files they are. */}
      <div className="mt-2 flex items-center gap-2">
        <button
          type="button"
          disabled={!!status?.indexing || rebuilding}
          onClick={() => void rebuildIndex()}
          title={"Re-walk the indexed folders so the credential denylist applies "
                 + "to them. This reads your documents again — nothing happens "
                 + "until you click."}
          className="rounded-md bg-surface hover:bg-float disabled:opacity-50 px-2 py-1 text-[12px]"
        >
          {rebuilding ? "rebuilding…" : "rebuild index"}
        </button>
        {rebuildMsg && (
          <span className="font-mono text-[11px] text-muted">{rebuildMsg}</span>
        )}
      </div>
      {rebuildErr && (
        <p role="alert" className="font-mono text-[11px] text-red mt-1">
          {rebuildErr}
        </p>
      )}
      <div className={`font-mono text-[11px] mt-1.5 ${status?.error ? "text-red" : status?.running ? "text-moss" : "text-muted"}`}>
        {status?.indexing ? "● indexing…"
          : status?.error ? "▲ " + status.error
          : status?.running ? `● ready · ${status.sources.length} folder${status.sources.length === 1 ? "" : "s"}`
          : status?.sources.length ? "○ starts with your first grounded message"
          : "no folders indexed"}
      </div>
    </section>
  );
}

interface PresetRow {
  id: string;
  name: string;
}

/** Why a listed backend cannot be chosen, in the words the SERVER used.
 *
 *  The picker is where the choice is made, so the reason has to be readable
 *  here — the alternative is an option that looks fine, a failed write, and an
 *  error the user only sees after the fact. */
function harnessHint(h: HarnessInfo): string {
  if (!h.runnable) return `${h.label} cannot run a turn yet: ${h.pending}`;
  // The version is stated, not checked here: comparing it against what is
  // installed costs a subprocess, and the menu is wanted immediately. The
  // separate `?check=1` fetch does the comparison and raises the drift warning;
  // this line is the half that says what "it works" was established against.
  const measured = h.verified
    ? ` Measured against ${h.verified}.`
    : h.built_in
      // Rigma's own loop ships with Rigma, so there is no separate build it
      // could have been measured against. "Nothing has been verified" is not a
      // caveat here, it is the wrong sentence — and it made the built-in read as
      // the riskiest option on the list.
      ? " Built in, so it is this build."
      : " No build of this has been verified end to end.";
  if (!h.installed) {
    return `${h.label} needs ${h.needs} on this machine.${measured}`;
  }
  return `${h.drives}. It talks to Rigma's own /v1, so the model stays the `
    + `one tuned for this machine. It leaves behind: `
    + `${h.unsupported.join("; ")}.${measured}`;
}

/** The short reason shown inside the option itself, for a backend that is on
 *  the menu but not usable — the menu is honest, not filtered. */
function harnessShort(h: HarnessInfo): string {
  if (!h.runnable) return "not wired up yet";
  if (!h.installed) return "not installed";
  return "";
}

/** W5F1a: exported so a render test can reach the `<HarnessFacts>` call site this
 *  card holds (`Sidecar.tsx`'s D5 wiring). The wave-2 verifier measured that
 *  deleting that call left the whole suite green; a test has to mount the card
 *  that draws it, and the card is not the default export. */
export function SamplingCard() {
  const currentId = useChat((s) => s.currentId);
  // the cap follows the ENGINE's context — a hardcoded 32768 silently
  // clamped a 131072 the user had set (owner report 2026-07-21)
  const maxTok = useApp((s) => s.server?.ctx) || 262144;
  // AUDIT F11-2: the bounds come from the server (sessions.PARAM_RANGES, which
  // /api/server publishes) instead of a second table declared here. That table
  // had drifted: the panel offered a repeat_penalty the server 400s and capped
  // temperature below what it accepts.
  const ranges = useApp((s) => s.server?.paramRanges);
  const [params, setParams] = useState<Record<string, number>>({});
  const [prompt, setPrompt] = useState("");
  const [dirty, setDirty] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [presets, setPresets] = useState<PresetRow[]>([]);
  const [presetId, setPresetId] = useState("");
  // How hard the model thinks. Qwen3.8 publishes four reasoning levels and its
  // chat template reads `reasoning_effort`; Rigma could only send a binary
  // enable_thinking, and the UI could not send even that — the field was not
  // rendered anywhere. Applies per chat and needs NO engine restart.
  const [effort, setEffort] = useState("");
  // Which agent backend owns this chat. The current value lives in the chat
  // store (it is set when the chat is opened and patched on change); the MENU
  // is fetched once, because it is static for the life of the server process.
  const harness = useChat((s) => s.harness);
  const setHarness = useChat((s) => s.setHarness);
  const permission = useChat((s) => s.permission);
  const setPermission = useChat((s) => s.setPermission);
  // R6-ACP-TURN: which of mcode's two wires drives this chat.
  const mcodeTransport = useChat((s) => s.mcodeTransport);
  const setMcodeTransport = useChat((s) => s.setMcodeTransport);
  // R3-UI-1: creates the chat a per-chat setting belongs to, rather than
  // dropping the write when none is open yet.
  const ensureSession = useChat((s) => s.ensureSession);
  // IMP-4 / AUDIT 13-3: the per-chat tool grants. Held LOCALLY rather than in
  // the chat store because only this card renders them, and the session body
  // is already fetched below for the sampling fields.
  const [grants, setGrants] = useState<Grants>(NO_GRANTS);
  const [grantErr, setGrantErr] = useState<string | null>(null);
  // R6-ACP-CONTROL: the id MCODE knows this chat by, which is not the chat's own id.
  // Read from the fetch below rather than fetched again — the control plane acts on an
  // mcode SESSION, and there is none until the first turn has run.
  const [mcodeSession, setMcpSession] = useState("");
  /* Whether a turn is running anywhere. Used ONLY to notice the moment one ENDS, because
     that is when mcode may have created (or renamed) this chat's backend session — and
     the effect above is keyed on `currentId`, which a turn does not change. */
  const anyStreaming = useChat(selectAnyStreaming);
  const wasStreaming = useRef(false);
  const [menu, setMenu] = useState<HarnessInfo[]>([]);
  // The one backend that moved, if any. Only INSTALLED ones count: a backend
  // that is not here cannot have drifted, and reporting it would be noise.
  const drifted = menu.find((h) => h.installed && h.drift === true);
  // R3-HARN-1: the backend this chat is actually on, so the disclosure under
  // the picker can describe the SELECTED one rather than only the unusable ones.
  // The stored name may not be on the menu (a moved checkout), so the fallback
  // is the name itself with nothing known about it.
  const selectedHarness = menu.find((h) => h.name === harness);

  useEffect(() => {
    api.listHarnesses().then((d) => setMenu(d.harnesses)).catch(() => {});
    // Then the expensive half, in the background: which build each backend
    // ACTUALLY is. Deliberately a second request, so a subprocess per backend
    // delays the warning rather than the menu. A failure is silent — a check
    // that could not run must not look like a backend that is wrong.
    api.listHarnesses(true).then((d) => setMenu(d.harnesses)).catch(() => {});
  }, []);

  useEffect(() => {
    fetch("/api/presets")
      .then((r) => r.json())
      .then((d: unknown) => Array.isArray(d) && setPresets(d as PresetRow[]))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!currentId) return;
    // (REVIEW-2026-11 frontend-2) a slower answer for the chat just left must not
    // land its prompt, params and grants in this one, where Save would write them.
    let live = true;
    api.getSession(currentId).then((s) => {
      if (!live) return;
      const raw = (s as unknown as { params?: Record<string, number>;
                                     system_prompt?: string;
                                     preset_id?: string });
      const loaded = { ...(raw.params ?? {}) };
      // retro-clamp EVERY field to the server's range: a value saved before
      // these limits existed (the 2,500,000 max-tokens era, or a repeat_penalty
      // the validator now refuses) must not survive a reload and 400 the next
      // save. Unknown keys pass through untouched. `ranges` is deliberately not
      // a dependency — the fallback mirrors the server, and re-running this on
      // every poll would wipe what the user is typing.
      for (const k of Object.keys(loaded))
        loaded[k] = clampParam(k, loaded[k], ranges, maxTok);
      setParams(loaded);
      setPrompt(raw.system_prompt ?? "");
      setPresetId(raw.preset_id ?? "");
      setEffort(String((s as unknown as { effort?: string }).effort ?? ""));
      setGrants(readGrants(s));
      const hs = (s as unknown as { harness_sessions?: Record<string, string> })
        .harness_sessions;
      setMcpSession(String(hs?.mcode ?? ""));
      setDirty(false);
    }).catch(() => {});
    return () => { live = false; };
  }, [currentId]);

  // R7-CONTROL-SESSION: the backend session id is CREATED BY A TURN, and a turn does not
  // change `currentId` — so the effect above never re-ran and the control panel stayed
  // blocked with "it appears after the first turn" for the life of the chat, describing a
  // transition it could not observe.
  //
  // Read on the streaming -> idle edge, which is exactly when a turn has finished. A
  // separate, minimal fetch rather than widening the effect above: that one also reloads
  // the sampling fields and the system prompt, and re-running it on every turn end would
  // wipe whatever the user is typing into them.
  useEffect(() => {
    const was = wasStreaming.current;
    wasStreaming.current = anyStreaming;
    if (!currentId || anyStreaming || !was) return;
    let live = true;
    api.getSession(currentId)
      .then((s) => {
        if (!live) return;
        const hs = (s as unknown as { harness_sessions?: Record<string, string> })
          .harness_sessions;
        const id = String(hs?.mcode ?? "");
        // Only when it CHANGED, so a chat with no mcode session does not re-render the
        // panel on every turn.
        setMcpSession((prev) => (prev === id ? prev : id));
      })
      .catch(() => {});
    return () => { live = false; };
  }, [anyStreaming, currentId]);

  // A grant is a real write, so it is NOT fire-and-forget: the server refuses
  // a bad value and the checkbox must not keep showing a permission the chat
  // does not have. Optimistic, then rolled back with the server's sentence.
  //
  // R3-UI-1: `ensureSession`, not `if (!currentId) return`. There is no chat
  // until one is opened or a first message is sent, and this fieldset renders
  // anyway — so the old guard made every box silently un-tickable on a fresh
  // page, which reads as a broken UI rather than a missing chat.
  const setGrant = async (key: GrantKey, on: boolean) => {
    const sid = await ensureSession();
    if (!sid) return;
    setGrants((g) => ({ ...g, [key]: on }));
    setGrantErr(null);
    try {
      await api.updateSession(sid, { [key]: on });
    } catch (e) {
      // R3-UI-2: undo THIS key, not a whole-object snapshot. prev = grants
      // was captured by this render, so ticking a second box during the first
      // write and then failing rolled the second box back too — the screen
      // stopped matching a grant whose own write had succeeded.
      setGrants((g) => ({ ...g, [key]: !on }));
      setGrantErr((e as Error).message || "could not save");
    }
  };

  const save = async () => {
    // R3-UI-1: Save is on screen whenever the panel is, so it must not be a
    // button that does nothing. It makes the chat it is saving into.
    const sid = await ensureSession();
    if (!sid) return;
    const clamped: Record<string, number> = {};
    for (const [k, v] of Object.entries(params))
      clamped[k] = clampParam(k, v, ranges, maxTok);
    setParams(clamped);
    setErr(null);
    try {
      await api.updateSession(sid,
        { params: clamped, system_prompt: prompt });
      setDirty(false);
    } catch (e) {
      // A rejected save used to clear `dirty` anyway: the button vanished and
      // the panel kept showing a value the engine was not using. Say what the
      // server said and leave Save in place.
      setErr((e as Error).message || "could not save");
    }
  };

  const num = (key: string, label: string, step: number,
               showMax = false) => {
    const r = rangeFor(key, ranges, maxTok) ?? { min: 0, max: 0 };
    return (
    <label className="flex items-center gap-2 text-[12.5px]">
      <span className="w-24 text-secondary">
        {label}
        {showMax && (
          <span className="block font-mono text-[10px] text-muted">
            reply cap · max {r.max.toLocaleString()}
          </span>
        )}
      </span>
      <input
        type="number"
        step={step}
        min={r.min}
        max={r.max}
        value={params[key] ?? ""}
        placeholder="default"
        onChange={(e) => {
          const v = e.target.value;
          setParams((p) => {
            const n = { ...p };
            if (v === "") delete n[key];
            else n[key] = Number(v);
            return n;
          });
          setDirty(true);
        }}
        onBlur={() => {
          // the min/max attributes only gate the SPINNER; typing walks straight
          // past them (owner demonstrated with 2,500,000 max tokens). Clamp to
          // the SERVER's range for real once focus leaves, and drop a value
          // that is not a number at all.
          setParams((p) => {
            const v = p[key];
            if (v == null) return p;
            if (!Number.isFinite(v)) {
              const n = { ...p };
              delete n[key];
              return n;
            }
            const clamped = clampParam(key, v, ranges, maxTok);
            return clamped === v ? p : { ...p, [key]: clamped };
          });
        }}
        className="flex-1 min-w-0 rounded-md bg-surface px-2 py-0.5 font-mono text-[12px] outline-none"
      />
    </label>
    );
  };

  return (
    <section className="rounded-lg bg-panel p-3 flex flex-col gap-1.5">
      <h3 className="section-title">
        this chat
      </h3>
      <label className="flex items-center gap-2 text-[12.5px]"
             title={"How hard the model thinks before answering. "
                    + "The model's chat template turns the level into its own "
                    + "steering text. Templates take different levels (Qwen4: "
                    + "low, high, xhigh; Qwen3.8: low, medium, xhigh), so the "
                    + "nearest one the loaded model takes is sent. "
                    + "Applies to THIS chat and takes effect on the next "
                    + "message — no engine restart."}>
        <span className="w-24 text-secondary">thinking</span>
        <select
          value={effort}
          aria-label="Thinking effort"
          onChange={async (e) => {
            const v = e.target.value;
            // R3-UI-2: create the chat rather than drop the write, like the
            // harness and permission pickers above.
            const sid = await ensureSession();
            if (!sid) return;
            const prev = effort;
            setEffort(v);
            try {
              await api.updateSession(sid, { effort: v });
            } catch (err) {
              setEffort(prev);
              setErr(errText(err));
            }
          }}
          className="flex-1 min-w-0 rounded-md bg-surface px-2 py-1 text-[12.5px] outline-none"
        >
          <option value="">model default</option>
          <option value="auto">auto - the model decides</option>
          <option value="on">on - think, model's own budget</option>
          <option value="off">off — no thinking</option>
          <option value="low">low</option>
          <option value="medium">medium</option>
          <option value="high">high</option>
          <option value="xhigh">xhigh — slowest, most careful</option>
        </select>
      </label>
      <label className="flex items-center gap-2 text-[12.5px]"
             title={"Which agent runs this chat's turns. Rigma's own loop is "
                    + "built for a weak local model: it repairs malformed tool "
                    + "calls, recovers fuzzy filenames, verifies artifacts and "
                    + "does one action per turn. An external backend brings its "
                    + "own tools and system prompt and inherits none of that, "
                    + "but it is a stronger agent. Either way it talks to the "
                    + "model Rigma tuned for this machine. Applies to THIS chat, "
                    + "from its next turn."}>
        <span className="w-24 text-secondary">agent</span>
        <select
          value={harness}
          aria-label="Agent harness"
          onChange={(e) => void setHarness(e.target.value)}
          className="flex-1 min-w-0 rounded-md bg-surface px-2 py-1 text-[12.5px] outline-none"
        >
          {/* If the menu has not arrived — or the stored backend is not on it,
              which is what a moved checkout looks like — show the value we
              actually have rather than a blank select. */}
          {harness && !menu.some((h) => h.name === harness) && (
            <option value={harness}>{harness}</option>
          )}
          {menu.map((h) => (
            <option key={h.name} value={h.name}
                    disabled={!h.runnable || !h.installed}
                    title={harnessHint(h)}>
              {h.label}
              {harnessShort(h) ? ` — ${harnessShort(h)}` : ""}
            </option>
          ))}
        </select>
      </label>
      {/* Native <option> never renders `title` — the popup is drawn by the OS,
          not the page — so the sentence explaining WHY a backend is greyed out
          sat on the one element that cannot show it (AUDIT F11-11). A disabled
          option cannot be selected either, so the reason was unreachable by any
          route. Render it for every unusable backend, under the picker. */}
      {menu.some((h) => !h.runnable || !h.installed) && (
        <ul className="flex flex-col gap-0.5 pl-24 pr-1">
          {menu.filter((h) => !h.runnable || !h.installed).map((h) => (
            <li key={h.name} className="text-[11px] text-muted leading-snug">
              <span className="text-secondary">{h.label}</span> — {harnessHint(h)}
            </li>
          ))}
        </ul>
      )}
      <HarnessFacts
        selectedHarness={selectedHarness}
        harness={harness}
        drifted={drifted}
      />
      {harness !== "native" && selectedHarness?.honours_permission !== false && (
        <label className="flex items-center gap-2 text-[12.5px]"
               title={"How much the agent may do without asking. full: it does "
                      + "not ask. smart: it classifies each action and asks when "
                      + "it judges the risk high — but headless has nobody to "
                      + "ask, so the RUN FAILS instead of auto-approving. off: "
                      + "the agent loses its tools entirely. None of these is "
                      + "\"no safety\": a hard, workspace-scoped policy still "
                      + "blocks recursive writes and deletes outside the "
                      + "workspace. Applies to THIS chat, from its next turn."}>
          <span className="w-24 text-secondary">permission</span>
          <select
            value={permission}
            aria-label="Agent permission mode"
            onChange={(e) => void setPermission(e.target.value)}
            className="flex-1 min-w-0 rounded-md bg-surface px-2 py-1 text-[12.5px] outline-none"
          >
            <option value="full">full — never asks</option>
            <option value="smart">smart — asks, so a turn can fail</option>
            <option value="off">off — no tools at all</option>
          </select>
        </label>
      )}
      {/* R6-ACP-TURN: mcode is driven over ONE of two wires, and they are not
          equivalent. `exec` projects a single turn; ACP holds a session, so it can
          report the queue, the delegation tree, the plan review and the live
          model/permission selects — and, the reason this control exists at all, it can
          ASK a question and wait for the answer.

          On `exec` nobody can answer, so `smart` deciding to ask blocks the chat
          PERMANENTLY rather than for one turn. That is stated in the option label
          rather than left in a tooltip, because it is the whole reason to switch.

          Gated on mcode: the field is mcode's, and showing it on DSH or Rigma's own
          loop would offer a knob that changes nothing. `exec` stays the default — it
          is the wire that has been exercised against a real engine. */}
      {harness === "mcode" && (
        <label className="flex items-center gap-2 text-[12.5px]"
               title={"Which of mcode's two wires drives this chat. exec: one turn, "
                      + "projected — the queue, the delegation tree and the live "
                      + "selects are not reported at all. acp: a real session, so all "
                      + "of those arrive AND a question can be answered. Applies to "
                      + "THIS chat, from its next turn."}>
          <span className="w-24 text-secondary">transport</span>
          <select
            value={mcodeTransport}
            aria-label="mcode transport"
            onChange={(e) => void setMcodeTransport(e.target.value)}
            className="flex-1 min-w-0 rounded-md bg-surface px-2 py-1 text-[12.5px] outline-none"
          >
            <option value="exec">exec — one turn, nothing can be answered</option>
            <option value="acp">acp — a session, so a question can be answered</option>
          </select>
        </label>
      )}
      {/* R6-ACP-CONTROL: the operations, under the selector that decides whether they
          are available. The panel renders its own reason when they are not, because
          `exec` is the DEFAULT and a panel that vanished would leave a user with no idea
          the control plane exists. */}
      {currentId && (
        <ControlPanel sessionId={currentId} harness={harness}
                      transport={mcodeTransport} hasSession={mcodeSession !== ""} />
      )}
      {/* R6-ACP-REACH: the two selectors above have to AGREE, and until now nothing
          said so at the point of choice. `smart` means "ask", and on `exec` there is
          nobody to ask — so mcode raises a permission request, the turn fails, and its
          guard then refuses to start ANY later session in this chat. The chat is
          permanently dead, and the only fix is to switch the transport or start a new
          chat. That is not a risk warning; it is a broken combination, and it was
          documented in a tooltip rather than shown.

          Rendered only for mcode, because `exec`/`acp` are mcode's wires and the same
          pairing on another backend would be a warning about nothing. */}
      {permissionTrap(harness, permission, mcodeTransport) !== "" && (
        <p className="rounded-md bg-surface px-2.5 py-1.5 text-[11.5px] text-amber">
          {permissionTrap(harness, permission, mcodeTransport)}
        </p>
      )}
      {/* IMP-4 / AUDIT 13-3: the server gates run_shell / start_job /
          run_python behind the session field `confirm_exec`, and 13-2 gates
          absolute reads and outbound POSTs behind two more. NO session
          defaults any of them and NO surface wrote them, so code execution
          was silently OFF for every chat — the owner's own tools were
          unreachable with nothing on screen to say why. Rendered for EVERY
          harness, not just an external agent: these gate Rigma's own loop
          too. Off is the honest starting point; turning one on is a real
          grant, so each sentence says exactly what it permits. */}
      <fieldset className="mt-1 rounded-md bg-surface px-2.5 py-2 flex flex-col gap-1.5">
        <legend className="px-1 text-[11.5px] text-muted">
          this chat may
        </legend>
        {GRANTS.map((g) => (
          <label key={g.key}
                 className="flex items-start gap-2 text-[12.5px] cursor-pointer">
            <input
              type="checkbox"
              checked={grants[g.key]}
              onChange={(e) => void setGrant(g.key, e.target.checked)}
              aria-label={g.label}
              className="mt-0.5 shrink-0 accent-amber"
            />
            <span className="min-w-0">
              <span className="text-primary">{g.label}</span>
              <span className="block text-[11px] text-muted leading-snug">
                {g.consequence}
              </span>
            </span>
          </label>
        ))}
        <p className="text-[10.5px] text-muted leading-snug">
          All three start off. A normal chat needs none of them; they only
          widen what the model may do on this PC.
        </p>
        {grantErr && <InlineError message={grantErr} />}
      </fieldset>
      <label className="flex items-center gap-2 text-[12.5px]">
        <span className="w-24 text-secondary">preset</span>
        <select
          value={presetId}
          onChange={async (e) => {
            const v = e.target.value;
            // R3-UI-2: create the chat rather than drop the write.
            const sid = await ensureSession();
            if (!sid) return;
            const prev = presetId;
            setPresetId(v);
            try {
              await api.updateSession(sid, { preset_id: v });
            } catch (err) {
              setPresetId(prev);
              setErr(errText(err));
            }
          }}
          aria-label="Preset"
          className="flex-1 min-w-0 rounded-md bg-surface px-2 py-1 text-[12.5px] outline-none"
        >
          <option value="">none</option>
          {presets.map((pr) => (
            <option key={pr.id} value={pr.id}>{pr.name}</option>
          ))}
        </select>
      </label>
      <textarea
        value={prompt}
        onChange={(e) => { setPrompt(e.target.value); setDirty(true); }}
        placeholder="system prompt (empty = default)"
        aria-label="System prompt"
        rows={3}
        className="rounded-md bg-surface px-2 py-1.5 text-[12.5px] outline-none resize-y placeholder:text-muted"
      />
      {num("temperature", "temperature", 0.05)}
      {num("dry_multiplier", "DRY", 0.05)}
      {num("repeat_penalty", "repeat pen.", 0.01)}
      {num("max_tokens", "max tokens", 1024, true)}
      <p className="text-[10.5px] text-muted leading-snug">
        max tokens caps ONE reply. The context window (the “of{" "}
        {Math.round(maxTok / 1024)}K” bar) is a different thing — how much of
        the conversation the model can see — and it is in{" "}
        <span className="text-secondary">engine</span> just below, because
        changing it restarts the engine.
      </p>
      {err && (
        <p role="alert" className="text-[11px] text-red">{err}</p>
      )}
      {dirty && (
        <button
          onClick={() => void save()}
          className="self-end rounded-md bg-amber/15 text-amber px-3 py-1 text-[12.5px] font-semibold"
        >
          save
        </button>
      )}
    </section>
  );
}


// One-click workflow setups: prompt + sampler profile + effort + tool
// posture + a Notes template + the how-to guide, per activity. The method
// knowledge lives in the product, not in the user's memory.
//
// Exported for its own test: the D4d delete control is a render line that no
// static render can reach (the method list arrives over fetch and the delete
// button only exists once a row is expanded).
export function MethodCard({ onApplied }: { onApplied?: () => void }) {
  const currentId = useChat((s) => s.currentId);
  const open = useChat((s) => s.open);
  const loadSessions = useChat((s) => s.loadSessions);
  // R3-UI-1: a method is applied to a chat; make one rather than drop the click.
  const ensureSession = useChat((s) => s.ensureSession);
  const [making, setMaking] = useState(false);
  const [importError, setImportError] = useState("");
  const importRef = useRef<HTMLInputElement>(null);
  const [methods, setMethods] = useState<Method[]>([]);
  const [active, setActive] = useState("");
  const [expanded, setExpanded] = useState("");
  const [applied, setApplied] = useState("");

  useEffect(() => {
    fetch("/api/methods")
      .then((r) => (r.ok ? r.json() : null))
      .then((d: { methods: Method[] } | null) => {
        if (d) setMethods(d.methods);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    setApplied("");
    if (!currentId) return;
    api.getSession(currentId)
      .then((s) => setActive(String((s as { method?: string }).method ?? "")))
      .catch(() => {});
  }, [currentId]);

  const importFile = async (f: File) => {
    try {
      const doc = JSON.parse(await f.text()) as unknown;
      const saved = await importMethod(doc);
      setMethods(await listMethods());
      setExpanded(saved.id);
    } catch (e) {
      setImportError((e as Error).message || "that file is not a method");
    }
  };

  // opens a chat bound to a draft: the model there is offered the builder
  // tools and nothing else, so it can only build a method
  const startDraft = async () => {
    if (making) return;
    setMaking(true);
    try {
      const d = await createDraft();
      await loadSessions();
      await open(d.session_id);
    } catch { /* the panel stays as it is */ }
    setMaking(false);
  };

  const apply = async (id: string) => {
    // R3-UI-1: a method is applied TO a chat, so make the chat rather than
    // dropping the click. The error path below already exists because a refused
    // apply used to be indistinguishable from a dead button — the guard was the
    // same dead button, one line earlier.
    const sid = await ensureSession();
    if (!sid) return;
    setImportError("");
    try {
      const r = await fetch(`/api/sessions/${sid}/method`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ id }),
      });
      if (!r.ok) {
        // AUDIT F11-4: a refused apply used to do nothing at all — no state,
        // no message, no way to tell it from a dead button.
        setImportError(await responseError(r));
        return;
      }
      setActive(id);
      setApplied(id);
      onApplied?.();
    } catch (e) {
      setImportError((e as Error).message);
    }
  };

  /** D4d: delete one of the user's own methods. Built-ins have no button at
   *  all, so the route's "built-in methods cannot be deleted" sentence is a
   *  backstop rather than the expected path — and when it does arrive (a
   *  renamed built-in, a stale list) it is shown verbatim. */
  const remove = async (m: Method) => {
    if (!window.confirm(`Delete the method “${m.name}”? This cannot be undone.`))
      return;
    setImportError("");
    try {
      await deleteMethod(m.id);
      setMethods(await listMethods());
    } catch (e) {
      setImportError((e as Error).message);
    }
  };

  return (
    <section className="rounded-lg bg-panel p-3 flex flex-col gap-1.5">
      <h3 className="section-title">
        method
      </h3>
      <p className="text-[11.5px] text-muted -mt-0.5">
        set this chat up for what you're doing — prompt, sampling, thinking
        and a notes template in one click
      </p>
      <div className="flex items-center gap-1.5 flex-wrap">
        <button
          onClick={() => void startDraft()}
          disabled={making}
          className="rounded-md bg-surface hover:bg-float text-secondary px-2.5 py-1 text-[12px] disabled:opacity-40"
        >
          {making ? "opening…" : "+ Create method"}
        </button>
        <button
          onClick={() => importRef.current?.click()}
          title="load a method someone shared with you"
          className="rounded-md bg-surface hover:bg-float text-secondary px-2.5 py-1 text-[12px]"
        >
          Import
        </button>
        <input
          ref={importRef}
          type="file"
          accept="application/json,.json"
          hidden
          onChange={(e) => {
            const f = e.target.files?.[0];
            e.target.value = "";
            if (f) void importFile(f);
          }}
        />
      </div>
      {importError && (
        <p className="text-[11px] text-red">{importError}</p>
      )}
      <ul className="flex flex-col gap-1 mt-1">
        {methods.map((m) => {
          const open = expanded === m.id;
          return (
            <li key={m.id} className="rounded-md bg-surface/60">
              <button
                className="w-full flex items-center gap-2 px-2.5 py-1.5 text-left"
                onClick={() => setExpanded(open ? "" : m.id)}
                aria-expanded={open}
              >
                <span className={`font-mono text-[11px] ${
                  active === m.id ? "text-moss" : "text-muted"}`}>
                  {active === m.id ? "●" : "○"}
                </span>
                <span className="text-[12.5px] text-primary">{m.name}</span>
                <span className="flex-1 truncate text-[11px] text-muted">
                  {m.tagline}
                </span>
                <span className="font-mono text-[11px] text-muted">
                  {open ? "▾" : "▸"}
                </span>
              </button>
              {open && (
                <div className="px-2.5 pb-2 flex flex-col gap-1.5">
                  <ul className="flex flex-col gap-1">
                    {m.guide.map((g, i) => (
                      <li key={i} className="text-[11.5px] text-secondary flex gap-1.5">
                        <span className="text-muted">·</span>
                        <span>{g}</span>
                      </li>
                    ))}
                  </ul>
                  <div className="flex items-center gap-2 flex-wrap">
                    <button
                      onClick={() => void apply(m.id)}
                      className="rounded-md bg-amber/15 text-amber px-2.5 py-1 text-[12px] font-semibold"
                    >
                      {applied === m.id ? "applied ✓"
                        : active === m.id ? "re-apply" : "use this method"}
                    </button>
                    <a
                      href={exportUrl(m.id)}
                      download={`${m.id}.json`}
                      title="save this method as a file you can share"
                      className="rounded-md bg-surface hover:bg-float text-muted px-2.5 py-1 text-[12px]"
                    >
                      Export
                    </a>
                    {!m.builtin && (
                      <button
                        type="button"
                        onClick={() => void remove(m)}
                        title="delete this method from your library"
                        aria-label={`delete method ${m.name}`}
                        className="rounded-md bg-surface hover:bg-float text-muted hover:text-red px-2.5 py-1 text-[12px]"
                      >
                        Delete
                      </button>
                    )}
                  </div>
                  {/* what the method actually CONTAINS — running its macros
                      belongs to the strip above the composer, not here */}
                  {(m.rules?.length || m.macros?.length ||
                    m.workflows?.length) ? (
                    <div className="flex flex-col gap-1 pt-1">
                      {m.rules && m.rules.length > 0 && (
                        <p className="text-[11px] text-muted">
                          <span className="font-mono">rules</span>{" "}
                          {m.rules.length}
                        </p>
                      )}
                      {m.macros && m.macros.length > 0 && (
                        <p className="text-[11px] text-muted">
                          <span className="font-mono">macros</span>{" "}
                          {m.macros.map((x) => x.label).join(", ")}
                        </p>
                      )}
                      {m.workflows && m.workflows.length > 0 && (
                        <p className="text-[11px] text-muted">
                          <span className="font-mono">workflows</span>{" "}
                          {m.workflows.map((x) => x.label).join(", ")}
                        </p>
                      )}
                      {active === m.id && m.macros && m.macros.length > 0 && (
                        <p className="text-[11px] text-muted">
                          the buttons are above the message box
                        </p>
                      )}
                    </div>
                  ) : null}
                  {applied === m.id && (
                    <p className="text-[11px] text-muted">
                      prompt, sampling, effort and tools set — notes got the
                      template only if they were empty
                    </p>
                  )}
                </div>
              )}
            </li>
          );
        })}
      </ul>
    </section>
  );
}

// rendered inside the draggable FloatWindow — no layout chrome of its own
export default function Sidecar() {
  // applying a method rewrites prompt/params server-side; remount the cards
  // below so they re-fetch — without this the panel looked unchanged and
  // the apply button read as broken (owner report 2026-07-21)
  const [rev, setRev] = useState(0);
  const currentId = useChat((s) => s.currentId);
  const [draftId, setDraftId] = useState("");

  // a creation chat carries method_draft_id; the builder panel replaces the
  // usual cards there, because none of them apply while building
  useEffect(() => {
    setDraftId("");
    if (!currentId) return;
    api.getSession(currentId)
      .then((s) =>
        setDraftId(String((s as { method_draft_id?: string })
          .method_draft_id ?? "")))
      .catch(() => {});
  }, [currentId]);

  if (draftId) return <MethodBuilder draftId={draftId} />;

  // Order is deliberate and owner-chosen (2026-07-30): what you touch every
  // turn first, what you set up occasionally next, what you configure once
  // last. Methods used to lead — six cards of setup above the two controls
  // actually reached for mid-conversation.
  return (
    <>
      <SamplingCard key={`s${rev}`} />
      <EngineCard key={`e${rev}`} />
      <MethodCard onApplied={() => setRev((r) => r + 1)} />
      <GroundingCard key={`g${rev}`} />
    </>
  );
}
