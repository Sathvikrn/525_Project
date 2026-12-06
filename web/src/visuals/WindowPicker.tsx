// Shared controls: choose a validation/test window (subject → activity → window) and the available sensors.
import { useEffect } from "react";
import { Constants, useApi } from "../api";
import { WindowIndex } from "./data";

export type WindowSel = { subject: number; activity: string; i: number };

export function useWindowIndex() { return useApi<WindowIndex>("/api/windows"); }

export function WindowPicker({ sel, setSel }: { sel: WindowSel | null; setSel: (s: WindowSel) => void }) {
  const idx = useWindowIndex();
  const subjects = idx.data?.subjects ?? [];
  useEffect(() => {
    if (!sel && subjects.length) {
      const s = subjects.find((x) => x.split === "test") ?? subjects[0];
      setSel({ subject: s.subject, activity: Object.keys(s.activities)[0], i: 3 });
    }
  }, [sel, subjects, setSel]);
  if (idx.error) return <div className="viz-note">Windows unavailable: {idx.error}</div>;
  if (!sel || !subjects.length) return <div className="viz-note">Loading windows…</div>;
  const subj = subjects.find((s) => s.subject === sel.subject) ?? subjects[0];
  const acts = Object.keys(subj.activities);
  const list = subj.activities[sel.activity] ?? subj.activities[acts[0]];
  return (
    <>
      <label className="field">Subject (unseen in training)
        <select value={sel.subject} onChange={(e) => {
          const s = subjects.find((x) => x.subject === Number(e.target.value))!;
          const a = s.activities[sel.activity] ? sel.activity : Object.keys(s.activities)[0];
          setSel({ subject: s.subject, activity: a, i: Math.min(sel.i, s.activities[a].length - 1) });
        }}>
          {subjects.map((s) => <option key={s.subject} value={s.subject}>#{s.subject} ({s.split})</option>)}
        </select>
      </label>
      <label className="field">Activity
        <select value={sel.activity} onChange={(e) => setSel({ ...sel, activity: e.target.value, i: Math.min(sel.i, subj.activities[e.target.value].length - 1) })}>
          {acts.map((a) => <option key={a}>{a}</option>)}
        </select>
      </label>
      <label className="field" style={{ minWidth: 150 }}>Window {sel.i + 1} / {list.length}
        <input type="range" min={0} max={list.length - 1} value={sel.i} onChange={(e) => setSel({ ...sel, i: Number(e.target.value) })} />
      </label>
    </>
  );
}

export function windowId(idx: WindowIndex | null, sel: WindowSel | null): number | null {
  if (!idx || !sel) return null;
  const s = idx.subjects.find((x) => x.subject === sel.subject);
  const list = s?.activities[sel.activity];
  return list ? list[Math.min(sel.i, list.length - 1)] : null;
}

export function SensorToggles({ constants, available, setAvailable }: {
  constants: Constants | null; available: string[]; setAvailable: (a: string[]) => void;
}) {
  if (!constants) return null;
  return (
    <div className="seg" data-tour="sensors">
      {Object.entries(constants.modalities).map(([id, m]) => {
        const on = available.includes(id);
        return (
          <button key={id} className={on ? "on" : ""} onClick={() => setAvailable(on ? available.filter((x) => x !== id) : [...available, id])}>
            {on ? "●" : "○"} {m.label}
          </button>
        );
      })}
    </div>
  );
}
