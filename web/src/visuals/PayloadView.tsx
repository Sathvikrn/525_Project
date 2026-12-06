// Generic renderer for a plug-in's optional visualization_payload() (spike rasters, heatmaps, lines, bars).
// New model plug-ins get their own internal visuals on the site without any frontend change.
import { useEffect, useRef } from "react";
import { LineChart, PALETTE, useWidth } from "./kit";

type Item = { kind: string; z?: number[][]; y?: number[][]; series?: string[]; spikes?: number[][]; labels?: (string | number)[]; values?: number[]; text?: string; x_label?: string; y_label?: string };

function cssVar(name: string) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#888"; }

function Grid({ z, raster, height = 160 }: { z: number[][]; raster?: boolean; height?: number }) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const cv = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = cv.current;
    if (!c || !z.length) return;
    const rows = z.length, cols = z[0].length;
    const dpr = window.devicePixelRatio || 1;
    c.width = w * dpr; c.height = height * dpr;
    const ctx = c.getContext("2d")!;
    ctx.scale(dpr, dpr);
    ctx.fillStyle = cssVar("--bg-sunk"); ctx.fillRect(0, 0, w, height);
    const flat = z.flat();
    const lo = Math.min(...flat), hi = Math.max(...flat);
    const cw = w / cols, ch = height / rows;
    const accent = cssVar("--c1"), neg = cssVar("--c2");
    for (let r = 0; r < rows; r++) for (let k = 0; k < cols; k++) {
      const v = z[r][k];
      if (raster) {
        if (v) { ctx.fillStyle = accent; ctx.fillRect(k * cw, r * ch, Math.max(1, cw - .3), Math.max(1, ch - .3)); }
      } else {
        const m = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
        ctx.globalAlpha = Math.min(1, Math.abs(v) / m);
        ctx.fillStyle = v >= 0 ? accent : neg;
        ctx.fillRect(k * cw, r * ch, cw + .5, ch + .5);
        ctx.globalAlpha = 1;
      }
    }
  }, [z, w, height, raster]);
  return <div ref={ref}><canvas ref={cv} style={{ width: w, height, borderRadius: 8, display: "block" }} /></div>;
}

export default function PayloadView({ payload }: { payload: Record<string, Item> }) {
  const entries = Object.entries(payload);
  if (!entries.length) return <div className="viz-note">This model provides no internal visualisations.</div>;
  return (
    <div style={{ display: "grid", gap: 16 }}>
      {entries.map(([title, it]) => (
        <div key={title}>
          <div style={{ fontSize: 12, fontWeight: 700, color: "var(--text-2)", marginBottom: 4 }}>{title}</div>
          {it.kind === "raster" && it.spikes && <Grid z={it.spikes} raster height={Math.min(220, Math.max(60, it.spikes.length * 3))} />}
          {it.kind === "heatmap" && it.z && <Grid z={it.z} height={160} />}
          {it.kind === "lines" && it.y && (
            <LineChart height={180} xLabel={it.x_label} series={it.y.map((row, i) => ({ key: `${i}`, label: it.series?.[i] ?? `${i}`, color: PALETTE[i % PALETTE.length], y: row, width: 1.5 }))} />
          )}
          {it.kind === "bar" && it.values && (
            <svg width="100%" height={90} viewBox={`0 0 ${it.values.length} 10`} preserveAspectRatio="none">
              {it.values.map((v, i) => {
                const m = Math.max(...it.values!.map(Math.abs)) || 1;
                const h = (Math.abs(v) / m) * 5;
                return <rect key={i} x={i + .1} width={.8} y={v >= 0 ? 5 - h : 5} height={h} fill={v >= 0 ? "var(--c1)" : "var(--c2)"} />;
              })}
            </svg>
          )}
          {it.kind === "text" && <p>{it.text}</p>}
          {(it.x_label || it.y_label) && it.kind === "heatmap" && <div className="viz-note">{it.y_label} ↓ · {it.x_label} →</div>}
        </div>
      ))}
    </div>
  );
}
