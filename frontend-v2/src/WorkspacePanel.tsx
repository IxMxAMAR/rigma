// Sidebar workspace browser (owner request 2026-07-21): the active chat's
// workspace folder, always visible — what the model's file tools can touch.
// Refreshes when the chat changes and when a streaming turn finishes (that
// is when files appear).
import { useCallback, useEffect, useRef, useState } from "react";
import { selectStreaming, useChat } from "./chat/chatStore";
import { Edit as EditIcon, External, Refresh } from "./Icon";
import { pickWorkspace, saveWorkspace } from "./lib/workspace";
import { useApp } from "./store";

interface Entry {
  name: string;
  dir: boolean;
  size: number;
}

const kb = (n: number) =>
  n < 1024 ? `${n} B`
  : n < 1024 ** 2 ? `${(n / 1024).toFixed(0)} KB`
  : `${(n / 1024 ** 2).toFixed(1)} MB`;

export default function WorkspacePanel() {
  const currentId = useChat((s) => s.currentId);
  const streaming = useChat(selectStreaming);
  const [data, setData] = useState<{ path: string; entries: Entry[];
                                     missing?: boolean } | null>(null);
  const wasStreaming = useRef(false);

  const refresh = useCallback(async () => {
    if (!currentId) { setData(null); return; }
    try {
      const r = await fetch(`/api/sessions/${currentId}/workspace`);
      const d: unknown = await r.json();
      // (REVIEW-2026-11 frontend-5) a listing for the chat just left must not
      // repaint this one, nor publish its folder to the header.
      if (useChat.getState().currentId !== currentId) return;
      if (r.ok && d && typeof d === "object" && "entries" in (d as object))
        setData(d as { path: string; entries: Entry[] });
      else setData(null);
    } catch {
      if (useChat.getState().currentId === currentId) setData(null);
    }
  }, [currentId]);

  useEffect(() => { setData(null); void refresh(); }, [refresh]);
  const setWorkspacePath = useApp((s) => s.setWorkspacePath);
  useEffect(() => {
    setWorkspacePath(data?.path ?? "");
  }, [data?.path, setWorkspacePath]);
  useEffect(() => {
    // falling edge of streaming = a turn just finished; files may have changed
    if (wasStreaming.current && !streaming) void refresh();
    wasStreaming.current = !!streaming;
  }, [streaming, refresh]);

  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [pickError, setPickError] = useState("");
  // (REVIEW-2026-11 frontend-3) The Explorer dialog deactivates the window, which
  // blurs the input; that blur must not save the half-typed path or close the form.
  const picking = useRef(false);
  if (!currentId) return null;
  const savePath = async () => {
    const v = draft.trim();
    const saved = await saveWorkspace(currentId, v);
    if (useChat.getState().currentId !== currentId) return;
    if (!saved.ok) { setPickError(saved.error); return; }
    setPickError("");
    setEditing(false);
    void refresh();
  };
  // The OS picker returns a path; saving still goes through the session POST,
  // so there is one write path. A cancel returns an empty path and changes
  // nothing.
  const browse = async () => {
    setPickError("");
    picking.current = true;
    const r = await pickWorkspace(currentId, draft.trim() || data?.path || "")
      .finally(() => { picking.current = false; });
    if (!r.ok) { setPickError(r.error); return; }
    if (!r.path) return;
    setDraft(r.path);
    const saved = await saveWorkspace(currentId, r.path);
    // the dialog is modal, so the user may be in another chat by now
    if (useChat.getState().currentId !== currentId) return;
    if (!saved.ok) { setPickError(saved.error); return; }
    setEditing(false);
    void refresh();
  };
  return (
    // flex-1: take the sidebar's leftover height instead of hugging the
    // list and leaving a dead gap above the footer (owner report 2026-07-21:
    // "I have to scroll — what is all this space below it for?")
    <div className="px-2 pt-3 border-t border-white/5 mx-2 min-h-0 flex-1 flex flex-col">
      <div className="flex items-center gap-1.5 px-2 pb-0.5">
        <button
          onClick={() => { setDraft(data?.path ?? ""); setEditing(!editing); }}
          aria-label="Set workspace folder" title="click to change folder"
          className="text-[12px] text-muted hover:text-secondary flex-1 text-left inline-flex items-center gap-1.5"
        >
          workspace <EditIcon size={10} />
        </button>
        {data?.path && (
          <>
            <button
              onClick={() => {
                void fetch(`/api/sessions/${currentId}/workspace/open`,
                           { method: "POST" });
              }}
              aria-label="Open in file manager" title="open in Explorer"
              className="text-muted hover:text-amber"><External size={11} /></button>
            <button onClick={() => void refresh()} aria-label="Refresh workspace"
                    title="refresh"
                    className="text-muted hover:text-secondary"><Refresh size={11} /></button>
          </>
        )}
      </div>

      {editing && (
        <form className="px-2 pb-1.5" onSubmit={(e) => { e.preventDefault(); void savePath(); }}>
          <input autoFocus value={draft}
                 onChange={(e) => setDraft(e.target.value)}
                 onBlur={() => { if (!picking.current) void savePath(); }}
                 placeholder="D:\Writing"
                 aria-label="Workspace folder path"
                 className="w-full rounded-md bg-surface px-2 py-1 font-mono text-[11.5px] outline-none placeholder:text-muted" />
          {/* Owner request 2026-10-05: an Explorer picker instead of typing a
              path from memory. onMouseDown preventsDefault so the input's blur
              does not fire savePath before the dialog even opens. */}
          <div className="flex items-center gap-1.5 pt-1">
            <button type="button"
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() => void browse()}
                    aria-label="Browse for workspace folder"
                    title="pick a folder in Explorer"
                    className="rounded-md bg-surface px-2 py-0.5 font-mono text-[11px] text-muted hover:text-secondary">
              Browse…
            </button>
            {pickError && (
              <span className="font-mono text-[10.5px] text-red">{pickError}</span>
            )}
          </div>
        </form>
      )}
      {!data?.path && !editing && (
        <button onClick={() => { setDraft(""); setEditing(true); }}
                className="mx-2 mb-1 text-left font-mono text-[11px] text-muted hover:text-secondary">
          set a folder for this chat's files…
        </button>
      )}
      {!data?.path ? null : data.missing ? (
        <div className="px-2 font-mono text-[11px] text-red">folder missing</div>
      ) : data.entries.length === 0 ? (
        <div className="px-2 font-mono text-[11px] text-muted">empty</div>
      ) : (
        <ul className="overflow-y-auto flex-1 min-h-0 pb-1">
          {data.entries.map((e) => (
            <li key={e.name}
                className="flex items-baseline gap-2 px-2 py-0.5 rounded hover:bg-white/5"
                title={e.name}>
              <span className={`font-mono text-[11.5px] truncate flex-1 ${e.dir ? "text-secondary" : "text-primary/80"}`}>
                {e.dir ? e.name + "/" : e.name}
              </span>
              {!e.dir && (
                <span className="font-mono text-[10px] text-muted shrink-0">{kb(e.size)}</span>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
