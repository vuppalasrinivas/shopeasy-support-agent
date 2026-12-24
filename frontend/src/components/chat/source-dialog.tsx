"use client";
import { useEffect, useRef } from "react";
import type { Citation } from "@/lib/types";

// A native modal <dialog>: it traps focus, closes on Escape and returns focus afterwards.
export default function SourceDialog({ source, onClose }: { source: Citation | null; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (source && !dialog.open) dialog.showModal();
    if (!source && dialog.open) dialog.close();
  }, [source]);

  return (
    <dialog ref={ref} onClose={onClose} aria-labelledby="source-title"
      className="m-auto w-[min(40rem,calc(100vw-2rem))] rounded-lg p-0 shadow-xl backdrop:bg-slate-900/40">
      {source && (
        <div className="p-5">
          <div className="flex items-start justify-between gap-4">
            <div>
              <p className="text-xs font-medium uppercase tracking-wide text-slate-500">Source [{source.number}]</p>
              <h2 id="source-title" className="text-lg font-semibold">{source.title}</h2>
            </div>
            <button type="button" className="btn-secondary min-h-9 px-3 py-1" onClick={onClose} autoFocus>Close</button>
          </div>
          <p className="mt-3 max-h-[60vh] overflow-y-auto whitespace-pre-wrap text-sm leading-relaxed text-slate-800">
            {source.text || "The text of this source is not available."}
          </p>
          <p className="mt-3 text-xs text-slate-500">From ShopEasy&apos;s policy documents ({source.chunk_id}).</p>
        </div>
      )}
    </dialog>
  );
}
