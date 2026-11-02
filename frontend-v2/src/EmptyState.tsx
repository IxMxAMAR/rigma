// CONSTITUTION §33: an empty screen is an invitation to act — centered, muted,
// a mono-line glyph and one primary action. Never blank, and never a bare
// "nothing here".
//
// Its partner is LoadError, and the split is the point: "there is nothing here"
// and "the request failed" must never render as the same thing (AUDIT F11-3,
// F11-5). An empty state means the fetch SUCCEEDED and returned nothing; a
// failed one gets LoadError with a retry.
export default function EmptyState({ title, body, actionLabel, onAction }: {
  title: string;
  body: string;
  actionLabel?: string;
  onAction?: () => void;
}) {
  return (
    <div className="text-center pt-16 pb-4 flex flex-col items-center gap-2">
      <div className="text-[15px] text-amber/70" aria-hidden="true">
        ◇
      </div>
      <div className="font-display text-[17px] text-primary first-letter:uppercase">
        {title}
      </div>
      <p className="text-secondary text-[13.5px] max-w-[420px]">
        {body}
      </p>
      {actionLabel && onAction && (
        <button
          onClick={onAction}
          className="mt-1 rounded-lg bg-amber/15 text-amber px-3.5 py-1.5 text-[13px] font-semibold hover:bg-amber/25 active:scale-[0.98]"
        >
          {actionLabel}
        </button>
      )}
    </div>
  );
}
