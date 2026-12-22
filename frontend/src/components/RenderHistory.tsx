import { Download, History, Play, Trash2 } from "lucide-react";
import type { RenderRecord } from "../types";

interface RenderHistoryProps {
  renders: RenderRecord[];
  activeRenderId: string | null;
  onSelectRender: (render: RenderRecord) => void;
  onDeleteRender: (renderId: string) => void;
  t: Record<string, string>;
}

export function RenderHistory({
  renders,
  activeRenderId,
  onSelectRender,
  onDeleteRender,
  t,
}: RenderHistoryProps) {
  return (
    <section className="vs-card p-5 space-y-4">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <History className="w-4 h-4" style={{ color: "var(--accent)" }} />
          <h2 className="text-sm font-semibold tracking-tight">{t.renderHistory}</h2>
        </div>
        <span className="text-xs tabular-nums" style={{ color: "var(--ink-muted)" }}>
          {renders.length}
        </span>
      </div>

      {renders.length === 0 ? (
        <p className="text-xs leading-relaxed" style={{ color: "var(--ink-muted)" }}>
          {t.noRenders}
        </p>
      ) : (
        <div className="space-y-2 max-h-72 overflow-y-auto pr-0.5">
          {renders.map((r) => {
            const isActive = r.id === activeRenderId;
            return (
              <div
                key={r.id}
                className="flex items-center justify-between gap-2 p-2.5 rounded-xl transition-colors"
                style={{
                  backgroundColor: isActive
                    ? "color-mix(in srgb, var(--accent) 14%, var(--surface-soft))"
                    : "var(--surface-soft)",
                  border: `1px solid ${isActive ? "var(--accent)" : "var(--border-hairline)"}`,
                }}
              >
                <button
                  type="button"
                  onClick={() => onSelectRender(r)}
                  className="flex items-center gap-2.5 min-w-0 text-left flex-1"
                >
                  <span
                    className="w-7 h-7 rounded-full flex items-center justify-center shrink-0"
                    style={{
                      backgroundColor: isActive ? "var(--accent)" : "var(--card)",
                      color: isActive ? "var(--accent-ink)" : "var(--ink-primary)",
                    }}
                  >
                    <Play className="w-3.5 h-3.5 fill-current ml-0.5" />
                  </span>
                  <div className="min-w-0">
                    <div className="text-xs font-medium truncate">{r.label}</div>
                    <div className="text-[11px] flex items-center gap-1.5" style={{ color: "var(--ink-muted)" }}>
                      <span className="uppercase font-semibold">{r.mode}</span>
                      <span>·</span>
                      <span className="uppercase">{r.export_format}</span>
                      <span>·</span>
                      <span className="tabular-nums">
                        {new Date(r.created_at).toLocaleTimeString([], {
                          hour: "2-digit",
                          minute: "2-digit",
                        })}
                      </span>
                    </div>
                  </div>
                </button>

                <div className="flex items-center gap-1 shrink-0">
                  <a
                    href={r.download_url}
                    download
                    aria-label={`Download ${r.label}`}
                    className="p-1.5 rounded-lg hover:opacity-80"
                    style={{ color: "var(--ink-secondary)" }}
                  >
                    <Download className="w-4 h-4" />
                  </a>
                  <button
                    type="button"
                    onClick={() => onDeleteRender(r.id)}
                    aria-label={`Delete ${r.label}`}
                    className="p-1.5 rounded-lg hover:opacity-80"
                    style={{ color: "var(--ink-muted)" }}
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
