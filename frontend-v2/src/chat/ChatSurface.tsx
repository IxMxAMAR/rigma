// The Chat surface: inner rail (sessions) + transcript + composer.
// Right sidecar (params, grounding) arrives in Phase 4.
import { useEffect, useRef, useState } from "react";
import FloatWindow from "../FloatWindow";
import { Attach, Close, Download, Duplicate, Plus } from "../Icon";
import { CHAT_FILTER_EVENT } from "../lib/chatFilter";
import { responseError } from "../lib/listFetch";
import MacroStrip from "./MacroStrip";
import ModelPicker from "./ModelPicker";
import { useApp } from "../store";
import Sidecar from "./Sidecar";
import Transcript from "./Transcript";
import { selectStreaming, useChat } from "./chatStore";
import {
  commandQuery,
  helpText,
  isPermissionMode,
  matching,
  parseSlash,
  planFor,
  type SlashCommand,
} from "./commands";
import { isSendKey, isStopKey, isTypingTarget } from "./keyboard";

/** D3b: exported so a render test can reach the per-chat liveness dot. The wave-2
 *  verifier's lesson (W5F1a) is that a small render line inside an unexported
 *  component can be deleted with the whole suite green. */
export function SessionRail() {
  const sessions = useChat((s) => s.sessions);
  const currentId = useChat((s) => s.currentId);
  const open = useChat((s) => s.open);
  const newChat = useChat((s) => s.newChat);
  const deleteChat = useChat((s) => s.deleteChat);
  const duplicateChat = useChat((s) => s.duplicateChat);
  const search = useChat((s) => s.search);
  const drafts = useChat((s) => s.drafts);
  const [q, setQ] = useState("");
  const timer = useRef<number | null>(null);
  const filterRef = useRef<HTMLInputElement>(null);

  // IMP-9: `/` focuses the filter when the user is not already typing, and the
  // palette's "Filter chats" command reaches it through Ctrl+K. Ctrl+K itself
  // stays the palette's — see lib/chatFilter.ts for why.
  useEffect(() => {
    const focus = () => {
      filterRef.current?.focus();
      filterRef.current?.select();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "/" || e.ctrlKey || e.metaKey || e.altKey) return;
      if (isTypingTarget(e.target as HTMLElement | null)) return;
      e.preventDefault();
      focus();
    };
    window.addEventListener(CHAT_FILTER_EVENT, focus);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener(CHAT_FILTER_EVENT, focus);
      window.removeEventListener("keydown", onKey);
    };
  }, []);
  return (
    <aside className="w-[230px] shrink-0 bg-panel/60 flex flex-col border-r border-white/5">
      <div className="p-2 flex flex-col gap-1.5">
        <button
          onClick={() => void newChat()}
          className="w-full flex items-center gap-2 rounded-lg bg-surface hover:bg-float px-3 py-1.5 text-[13px] text-left active:scale-[0.98]"
        >
          <Plus className="text-amber" />
          new chat
        </button>
        <input
          ref={filterRef}
          value={q}
          onChange={(e) => {
            setQ(e.target.value);
            if (timer.current) window.clearTimeout(timer.current);
            timer.current = window.setTimeout(
              () => void search(e.target.value), 250);
          }}
          placeholder="search chats…  (/)"
          aria-label="Search chats"
          className="w-full rounded-md bg-surface px-3 py-1 text-[12.5px] outline-none placeholder:text-muted"
        />
      </div>
      <nav className="flex-1 overflow-y-auto px-2 pb-2" aria-label="Chats">
        {sessions.map((s) => (
          <div key={s.id}
               className={`group flex items-center rounded-md ${
                 s.id === currentId ? "bg-surface" : "hover:bg-white/5"}`}>
            <button
              onClick={() => void open(s.id)}
              aria-current={s.id === currentId ? "true" : undefined}
              className={`flex-1 min-w-0 text-left px-3 py-1.5 text-[13px] truncate ${
                s.id === currentId ? "text-primary" : "text-secondary"}`}
              title={s.title}
            >
              {s.title || "untitled"}
            </button>
            {/* An unsent draft is otherwise invisible: you cannot tell whether
                the paragraph belongs to this chat or the last one. Shown at
                rest, not on hover — it is state, not an action. */}
            {drafts[s.id]?.trim() ? (
              <span role="img" aria-label={`unsent draft in ${s.title}`}
                    title="unsent draft"
                    className="shrink-0 pr-1 text-amber">•</span>
            ) : null}
            {/* D3b: the server is still generating in this chat. Without it a
                reloaded rail showed a mid-turn chat as idle — the transcript's
                `partial` message was the only clue, and it reads as "interrupted".
                A dot rather than a word, like the draft marker: it is state, not
                an action. */}
            {s.streaming ? (
              <span role="img" aria-label={`generating in ${s.title}`}
                    title="still generating on the server"
                    className="shrink-0 pr-1 text-moss">●</span>
            ) : null}
            {/* Always rendered, not `hidden group-hover:flex`: a display:none
                control is outside the tab order, so export/duplicate/delete
                could not be reached by keyboard at all, and a touch device has
                no hover state so they did not exist there either (AUDIT F11-8).
                Muted at rest; full contrast on row hover or when one of them
                takes focus. */}
            <span className="flex items-center gap-0.5 pr-1.5 shrink-0 opacity-60
                             group-hover:opacity-100 focus-within:opacity-100">
              <a href={`/api/sessions/${s.id}/export?fmt=md`} download
                 title="export as markdown" aria-label={`export ${s.title}`}
                 className="p-0.5 text-muted hover:text-amber"><Download /></a>
              <button onClick={() => void duplicateChat(s.id)}
                      title="duplicate" aria-label={`duplicate ${s.title}`}
                      className="p-0.5 text-muted hover:text-primary"><Duplicate /></button>
              <button onClick={() => {
                        // permanent since 2026-11-02 (owner request): say so,
                        // and say what goes, before it happens
                        if (window.confirm(
                              `delete "${s.title || "untitled"}" permanently? ` +
                              "the conversation, its search history, cached " +
                              "engine state and undo snapshots are erased. " +
                              "this can't be undone."))
                          void deleteChat(s.id);
                      }}
                      title="delete" aria-label={`delete ${s.title}`}
                      className="p-0.5 text-muted hover:text-red"><Close /></button>
            </span>
          </div>
        ))}
      </nav>
    </aside>
  );
}

function ContextMeter() {
  const messages = useChat((s) => s.messages);
  const currentId = useChat((s) => s.currentId);
  const ctx = useApp((s) => s.server?.ctx ?? 0);
  const [busy, setBusy] = useState(false);
  const [compactErr, setCompactErr] = useState<string | null>(null);
  // engine-reported prompt_tokens from the last message that HAS stats —
  // but if newer messages exist past that point (tool-heavy turns could
  // miss stats), extend with a char-based estimate so the meter never
  // freezes on a stale number (owner report 2026-07-21: stuck at 8%)
  let ptoks = 0;
  let statsAt = -1;
  for (let i = messages.length - 1; i >= 0; i--) {
    const st = (messages[i] as { stats?: { prompt_tokens?: number } }).stats;
    if (st?.prompt_tokens) { ptoks = st.prompt_tokens; statsAt = i; break; }
  }
  let estimated = false;
  if (statsAt < messages.length - 1) {
    let extra = 0;
    for (let i = statsAt + 1; i < messages.length; i++) {
      const c = messages[i].content;
      extra += typeof c === "string" ? c.length
        : (c as unknown[]).length * 400;
    }
    if (extra > 0) { ptoks += Math.round(extra / 3); estimated = true; }
  }
  if (!ctx || !ptoks) return null;
  const frac = Math.min(1, ptoks / ctx);
  return (
    <div className="flex items-center gap-2 px-1 pb-1">
      <div className="w-28 h-1 rounded-full bg-surface overflow-hidden">
        <div className={`h-full ${frac > 0.85 ? "bg-red" : frac > 0.6 ? "bg-amber" : "bg-moss"}`}
             style={{ width: `${frac * 100}%` }} />
      </div>
      <span
        className="font-mono text-[10.5px] text-muted"
        title={"context window: how full the model's memory of this chat is. "
               + "Set at engine launch (Engine page) — not related to max "
               + "tokens, which caps reply length."}
      >
        ctx {estimated ? "~" : ""}{Math.round(frac * 100)}% of {Math.round(ctx / 1024)}K
      </span>
      {frac > 0.6 && currentId && (
        <button
          disabled={busy}
          // One line before it happens: compact shortens the visible transcript,
          // and without this the reasonable reading is "I just lost my
          // conversation" — the server archives, it does not delete.
          title={"Move the earlier turns of this chat into its archive to free " +
                 "context. Nothing is deleted — the archive stays on disk and " +
                 "the visible transcript gets shorter."}
          onClick={async () => {
            setBusy(true);
            setCompactErr(null);
            try {
              const r = await fetch(`/api/sessions/${currentId}/compact`,
                                    { method: "POST" });
              if (!r.ok) {
                // A refused compact used to look like nothing happening at all.
                setCompactErr(await responseError(r));
                return;
              }
              void useChat.getState().open(currentId);
            } catch (e) {
              setCompactErr((e as Error).message);
            } finally {
              setBusy(false);
            }
          }}
          className="font-mono text-[10.5px] text-amber hover:underline disabled:opacity-40"
        >
          {busy ? "compacting…" : "compact"}
        </button>
      )}
      {compactErr && (
        <span role="alert" className="font-mono text-[10.5px] text-red">
          {compactErr}
        </span>
      )}
    </div>
  );
}

/** Exported (like `SessionRail`) so a render test can reach the stop control
 *  for a remotely-owned turn — the wave-2 verifier's lesson (W5F1a) is that a
 *  small render line inside an unexported component can be deleted with the
 *  whole suite green. */
export function Composer() {
  const send = useChat((s) => s.send);
  const notice = useChat((s) => s.notice);
  const clearNotice = useChat((s) => s.clearNotice);
  const stop = useChat((s) => s.stop);
  const stopRemote = useChat((s) => s.stopRemote);
  const streaming = useChat(selectStreaming);
  const currentId = useChat((s) => s.currentId);
  // OD-13: the server is generating a turn THIS tab did not start. `streaming`
  // (the tab's own turn) is null here, so before this there was no control at
  // all — a reloaded chat could watch the turn but not cancel it.
  const remote = useChat((s) =>
    s.currentId ? s.remoteStreaming[s.currentId] === true : false);
  const stopRequested = useChat((s) =>
    s.currentId ? s.remoteStopRequested[s.currentId] === true : false);
  const images = useChat((s) => s.images);
  const addImage = useChat((s) => s.addImage);
  const removeImage = useChat((s) => s.removeImage);
  // The draft is keyed to the chat on screen (chatStore.drafts). As component
  // state it outlived the chat it was written for, so a paragraph typed in one
  // chapter and Entered after a switch was sent — and saved — in the other.
  const draft = useChat((s) => s.drafts[s.currentId ?? ""] ?? "");
  const setDraft = useChat((s) => s.setDraft);
  const ref = useRef<HTMLTextAreaElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const stage = (files: FileList | null) => {
    for (const f of files ?? []) {
      if (!f.type.startsWith("image/")) continue;
      const rd = new FileReader();
      rd.onload = () => typeof rd.result === "string" && addImage(rd.result);
      rd.readAsDataURL(f);
    }
  };

  // The half-typed command name, or null. Non-null is exactly when the menu
  // should be up: `/com` yes, `/compact` no — a finished command must not keep
  // a menu hovering over the line it was typed on.
  const query = commandQuery(draft.trim());
  const menuRows = query === null ? [] : matching(query);
  const [pick, setPick] = useState(0);
  // A shrinking list must not leave the highlight past its end, which would make
  // Enter run nothing at all.
  const selected = Math.min(pick, Math.max(0, menuRows.length - 1));

  /** Complete a partially typed name, keeping the caret at the end. */
  const complete = (name: string) => {
    setDraft(`/${name} `, useChat.getState().currentId ?? "");
    setPick(0);
  };

  /** Run one command and report what it did.
   *
   *  Everything goes through `planFor` first so the DECISION — including
   *  refusing a command whose argument is missing — is the tested pure part,
   *  and this switch only performs effects. */
  const runCommand = (name: string, args: string) => {
    const plan = planFor(name, args);
    if (plan.kind === "usage") {
      // Shown as a notice rather than an error: nothing failed, the user just
      // needs to know what to type. The transcript's notice line already exists
      // and is the right weight for it.
      useChat.getState().pushNotice(plan.message);
      return;
    }
    switch (plan.name) {
      case "help":
        useChat.getState().pushNotice(helpText());
        break;
      case "stop":
        stop();
        break;
      case "new":
        void useChat.getState().newChat();
        break;
      case "skills":
        useApp.getState().setSurface("skills");
        break;
      // R6-EXPORT: the route has existed all along
      // (`GET /api/sessions/{sid}/export`) and the per-session rail already links it;
      // what was missing was a way to reach it FROM THE COMPOSER, which is where
      // someone finishing a conversation actually is. No backend work.
      //
      // An <a> rather than a fetch: the route answers with
      // `Content-Disposition: attachment`, so the BROWSER owns the download and the
      // filename. Fetching would mean buffering the whole transcript and inventing a
      // filename the server had already chosen.
      //
      // `fmt=md` because that is what the rail offers and what a reader wants;
      // `fmt=json` stays reachable by URL for anyone who needs the raw session.
      case "export": {
        const sid = useChat.getState().currentId;
        if (!sid) {
          // Not silent: a command that does nothing looks like a broken app, and
          // this one has an obvious reason.
          useChat.getState().pushNotice("there is no chat to export yet");
          return;
        }
        const a = document.createElement("a");
        a.href = `/api/sessions/${sid}/export?fmt=md`;
        a.download = "";
        a.click();
        break;
      }
      case "compact":
        void useChat.getState().compactChat().then((msg) => {
          useChat.getState().pushNotice(msg);
        });
        break;
      case "permission": {
        if (!isPermissionMode(plan.args)) {
          useChat.getState().pushNotice(
            `unknown permission "${plan.args}" — off, smart or full`);
          return;
        }
        void useChat.getState().setPermission(plan.args);
        break;
      }
    }
  };

  const submit = () => {
    const text = draft.trim();
    if (!text || streaming) return;
    // A slash command is INTERCEPTED, never sent. That is the whole point: DSH's
    // own commands cannot be reached by typing them (see chat/commands.ts), so
    // sending `/compact` as prose would just ask the model to talk about
    // compacting.
    const cmd = parseSlash(text);
    if (cmd !== null) {
      setDraft("", useChat.getState().currentId ?? "");
      setPick(0);
      runCommand(cmd.name, cmd.args);
      return;
    }
    // The key is captured here, not read back after the await: send() creates a
    // session when there is none, and the rail stays clickable across it.
    const key = useChat.getState().currentId ?? "";
    setDraft("", key);
    // AUDIT F50: docs/audit-2026-09-04-full.md — the draft was cleared before
    // send()'s first await. A backend that was restarting took the typed
    // paragraph with it: no bubble, no error, no spinner, just an empty box.
    void send(text).then((started) => { if (!started) setDraft(text, key); });
  };

  // autosize: content height up to ~7 lines
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 168) + "px";
  }, [draft]);

  // IMP-9: switching chats puts the caret where the next message goes.
  useEffect(() => {
    ref.current?.focus();
  }, [currentId]);

  // IMP-9: Esc stops the turn — except when the palette owns Esc (it closes on
  // Esc) or focus is in a single-line input cancelling its own edit. See
  // chat/keyboard.ts for the rule.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!isStopKey(e, { streaming: streaming !== null,
                          paletteOpen: useApp.getState().paletteOpen })) return;
      e.preventDefault();
      stop();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [streaming, stop]);

  return (
    <div className="shrink-0 px-6 pb-5 pt-2">
      <div className="max-w-[760px] mx-auto">
      <ContextMeter />
      <MacroStrip />
      {images.length > 0 && (
        <div className="flex gap-2 pb-2">
          {images.map((u, i) => (
            <div key={i} className="relative">
              <img src={u} alt={`attachment ${i + 1}`}
                   className="h-14 w-14 object-cover rounded-md" />
              <button onClick={() => removeImage(i)}
                      aria-label="remove image"
                      className="absolute -top-1.5 -right-1.5 w-4 h-4 rounded-full bg-float text-muted hover:text-red text-[10px] leading-none">
                ×
              </button>
            </div>
          ))}
        </div>
      )}
      {/* What a command did. Above the composer rather than in the transcript
          because a command can run with no turn in flight, and the transcript
          belongs to the turn. Neutral colours, not red: "compacted" is not a
          failure, and an error-styled banner would teach the user to ignore it. */}
      {notice && (
        <div
          role="status"
          className="flex items-start gap-2 rounded-md bg-surface px-3 py-1.5 mb-1.5"
        >
          <span className="flex-1 min-w-0 whitespace-pre-wrap break-words text-[12px] text-secondary">
            {notice}
          </span>
          <button
            onClick={clearNotice}
            aria-label="dismiss"
            className="shrink-0 text-muted hover:text-secondary text-[12px] leading-none"
          >
            ×
          </button>
        </div>
      )}
      {/* OD-13: a stop control for a turn this tab did NOT start — a reload
          mid-generation, or a second tab. The server's own `streaming` flag is
          what puts this row on screen, and it is what takes it away: the tab
          only REQUESTS a stop, so the button says "stop requested…" until the
          server itself says the turn is over. It is a row above the composer
          rather than the composer's send/stop slot so that a queued message
          can still be sent while the remote turn finishes. */}
      {remote && !streaming && currentId && (
        <div role="status"
             className="flex items-center gap-2 rounded-md bg-amber/10 px-3 py-1.5 mb-1.5">
          <span className="flex-1 min-w-0 text-[12px] text-amber">
            this chat is still generating on the server — a reload or another
            tab started this turn
          </span>
          <button
            onClick={() => void stopRemote(currentId)}
            disabled={stopRequested}
            aria-label={stopRequested ? "stop requested" : "stop the remote turn"}
            title={stopRequested
              ? "the server has the stop request. It ends the turn in its own "
                + "time, and this row disappears when its own state says so."
              : "ask the server to stop the turn running in this chat. This "
                + "tab did not start it, so the server's state — not this "
                + "click — decides when it ends."}
            className="shrink-0 rounded-md bg-red/15 text-red px-3 py-1 text-[12px]
                       font-semibold disabled:opacity-50"
          >
            {stopRequested ? "stop requested…" : "stop it"}
          </button>
        </div>
      )}
      <div className="relative flex items-end gap-2 rounded-2xl bg-surface px-3.5 py-2.5
                      shadow-[inset_0_0_0_1px_var(--color-line),0_12px_32px_-12px_rgb(12_9_7/0.8)]
                      focus-within:shadow-[inset_0_0_0_1px_rgb(235_179_102/0.35),0_12px_32px_-12px_rgb(12_9_7/0.8)]">
        <CommandMenu rows={menuRows} selected={selected} onPick={complete} />
        <input ref={fileRef} type="file" accept="image/*" multiple hidden
               onChange={(e) => { stage(e.target.files); e.target.value = ""; }} />
        <button
          onClick={() => fileRef.current?.click()}
          aria-label="Attach images"
          title="attach images (needs a vision model)"
          className="shrink-0 text-muted hover:text-secondary pb-1"
        >
          <Attach />
        </button>
        <textarea
          ref={ref}
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onPaste={(e) => {
            if (e.clipboardData?.files?.length) stage(e.clipboardData.files);
          }}
          onKeyDown={(e) => {
            // The menu owns the arrows and Enter ONLY while it is open. Guarding
            // on `menuRows.length` is what keeps Enter as "send" for ordinary
            // prose — an unconditional arrow handler would break caret movement
            // in every multi-line message.
            if (menuRows.length > 0) {
              if (e.key === "ArrowDown") {
                e.preventDefault();
                setPick((p) => (p + 1) % menuRows.length);
                return;
              }
              if (e.key === "ArrowUp") {
                e.preventDefault();
                setPick((p) => (p - 1 + menuRows.length) % menuRows.length);
                return;
              }
              if (e.key === "Tab") {
                e.preventDefault();
                complete(menuRows[selected].name);
                return;
              }
              if (e.key === "Escape") {
                e.preventDefault();
                // Close the menu without clearing the draft: dropping what the
                // user typed to dismiss a hint would be hostile.
                setDraft(draft + " ", useChat.getState().currentId ?? "");
                return;
              }
              // Enter accepts the highlighted command rather than sending a
              // half-typed one. Shift+Enter still inserts a newline.
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                complete(menuRows[selected].name);
                return;
              }
            }
            if (isSendKey(e)) {
              e.preventDefault();
              submit();
            }
          }}
          rows={1}
          placeholder="Message the model…  (Enter to send, Shift+Enter for newline)"
          aria-label="Message"
          className="flex-1 bg-transparent resize-none outline-none text-[14px] placeholder:text-muted py-1"
        />
        {streaming ? (
          <button
            onClick={stop}
            className="shrink-0 rounded-xl bg-red/15 text-red px-3.5 py-1.5 text-[13px] font-semibold hover:bg-red/25 active:scale-[0.98]"
          >
            stop
          </button>
        ) : (
          <button
            onClick={submit}
            disabled={!draft.trim()}
            className="shrink-0 rounded-xl bg-amber text-canvas px-3.5 py-1.5 text-[13px] font-semibold hover:brightness-110 active:scale-[0.98] disabled:bg-amber/15 disabled:text-amber disabled:opacity-60 disabled:cursor-not-allowed"
          >
            send
          </button>
        )}
      </div>
      {/* IMP-9: the key hints stay visible once the placeholder is gone. */}
      <div className="flex items-center gap-3 px-1 pt-1 font-mono text-[10.5px] text-muted">
        <span>enter send</span>
        <span>shift+enter newline</span>
        {streaming && <span className="text-amber">esc stop</span>}
      </div>
      </div>
    </div>
  );
}

/** The command menu, shown only while the user is still typing a command NAME.
 *
 *  Keyboard-first and mouse-second, because this appears directly above a box
 *  the user is already typing in: moving a hand to the mouse mid-word is the
 *  thing a command menu is supposed to save you from. The parent owns the
 *  selected index so Up/Down and Enter work without this component needing to
 *  steal focus from the textarea.
 */
function CommandMenu({ rows, selected, onPick }: {
  rows: SlashCommand[];
  selected: number;
  onPick: (name: string) => void;
}) {
  if (rows.length === 0) return null;
  return (
    <div
      className="absolute bottom-full left-0 right-0 mb-1 rounded-md border border-line bg-panel shadow-lg overflow-hidden"
      role="listbox"
      aria-label="Commands"
    >
      {rows.map((c, i) => (
        <button
          key={c.name}
          role="option"
          aria-selected={i === selected}
          // onMouseDown, not onClick: the textarea's blur fires before a click
          // lands, and the menu unmounts on blur — so onClick never runs and the
          // command silently does nothing.
          onMouseDown={(e) => {
            e.preventDefault();
            onPick(c.name);
          }}
          className={`w-full text-left px-2.5 py-1.5 flex items-baseline gap-2 ${
            i === selected ? "bg-amber/10" : "hover:bg-surface"
          }`}
        >
          <span className="font-mono text-[12px] text-amber">/{c.name}</span>
          {c.takesArgs && c.argHint && (
            <span className="font-mono text-[10.5px] text-muted">{c.argHint}</span>
          )}
          <span className="text-[11.5px] text-secondary flex-1 min-w-0 truncate">
            {c.summary}
          </span>
        </button>
      ))}
    </div>
  );
}

export default function ChatSurface() {
  const loadSessions = useChat((s) => s.loadSessions);
  const [sidecar, setSidecar] = useState(false);
  // The lamp breathes while this chat is generating — this tab's turn, or one
  // the server is still running from a reload or another tab.
  const writing = useChat((s) => selectStreaming(s) !== null ||
    (s.currentId ? s.remoteStreaming[s.currentId] === true : false));
  useEffect(() => {
    void loadSessions();
  }, [loadSessions]);
  return (
    <div className="flex-1 flex min-w-0 min-h-0">
      <SessionRail />
      <div className="lamplight flex-1 flex flex-col min-w-0 min-h-0"
           data-writing={writing ? "" : undefined}>
        <button
          onClick={() => setSidecar(!sidecar)}
          aria-expanded={sidecar}
          aria-label="This chat's settings"
          title="this chat — grounding, sampling, workspace"
          className="absolute top-2 right-3 z-10 rounded-lg bg-surface/80 hover:bg-float px-2 py-0.5 font-mono text-[12px] text-secondary"
        >
          ⚙
        </button>
        <Transcript />
        <Composer />
      </div>
      <FloatWindow id="chat-settings" title="this chat" open={sidecar}
                   onClose={() => setSidecar(false)}>
        <Sidecar />
      </FloatWindow>
      <ModelPicker />
    </div>
  );
}
