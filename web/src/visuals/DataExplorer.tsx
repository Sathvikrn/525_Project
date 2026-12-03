// Comparison · Explore the real SIDDHA smartwatch windows. Switch window, activity or sensors and the traces
// morph to the new signal. "Model input" shows exactly the tensor every model receives (normalised, missing
// sensors zeroed).
import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { useCatalog, WindowData } from "./data";
import { ErrorNote, LineChart, Loading, Seg } from "./kit";
import { VisualProps } from "./types";
import { SensorToggles, useWindowIndex, WindowPicker, WindowSel, windowId } from "./WindowPicker";

const AXIS_COLOR = ["var(--c1)", "var(--c2)", "var(--c3)"];

export default function DataExplorer(_: VisualProps) {
  const { constants } = useCatalog();
  const idx = useWindowIndex();
  const [sel, setSel] = useState<WindowSel | null>(null);
  const [view, setView] = useState<"raw" | "model">("raw");
  const [available, setAvailable] = useState<string[]>(["watch_acc", "watch_gyro"]);
  const [win, setWin] = useState<WindowData | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const wid = windowId(idx.data, sel);
  useEffect(() => {
    if (wid == null) return;
    api<WindowData>(`/api/windows/${wid}`).then(setWin, (e) => setErr(String(e.message ?? e)));
  }, [wid]);

  const panels = useMemo(() => {
    if (!win || !constants) return [];
    return Object.entries(constants.modalities).map(([id, m]) => {
      const off = view === "model" && !available.includes(id);
      return {
        id, label: m.label, off,
        series: m.channels.map((ci, k) => ({
          key: `${ci}`, label: constants.channels[ci], color: AXIS_COLOR[k],
          y: (view === "raw" ? win.raw[ci] : win.normalized[ci]).map((v) => (off ? 0 : v)),
        })),
      };
    });
  }, [win, constants, view, available]);

  if (idx.error) return <ErrorNote error={idx.error} />;
  return (
    <div>
      <div className="viz-controls" data-tour="picker"><WindowPicker sel={sel} setSel={setSel} /></div>
      <div className="viz-controls">
        <div data-tour="view"><Seg value={view} onChange={setView} options={[{ value: "raw", label: "Original signal" }, { value: "model", label: "Model input" }]} /></div>
        {view === "model" && <SensorToggles constants={constants} available={available} setAvailable={setAvailable} />}
      </div>
      {err && <ErrorNote error={err} />}
      {!win ? <Loading what="window" /> : (
        <div data-tour="traces">
          {panels.map((p) => (
            <div key={p.id} style={{ marginBottom: 6 }}>
              <div style={{ fontSize: 12, fontWeight: 700, color: p.off ? "var(--bad)" : "var(--text-2)" }}>
                {p.label} {p.off && "· MISSING → zeroed"} <span className="viz-note">({view === "raw" ? "raw units" : "z-score"})</span>
              </div>
              <LineChart height={170} series={p.series} xMax={99} fmtY={(v) => v.toFixed(1)}
                yMin={view === "model" ? -3 : undefined} yMax={view === "model" ? 3 : undefined} />
            </div>
          ))}
          <div className="legend"><span><i style={{ background: AXIS_COLOR[0] }} />x axis</span><span><i style={{ background: AXIS_COLOR[1] }} />y axis</span><span><i style={{ background: AXIS_COLOR[2] }} />z axis</span>
            <span className="viz-note">100 samples = 5 s at 20 Hz · subject #{win.subject} · {win.activity}</span></div>
        </div>
      )}
    </div>
  );
}
