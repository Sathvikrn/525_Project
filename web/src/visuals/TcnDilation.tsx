// Beginner/Intermediate · TCN: stacked causal convolutions whose dilation doubles each layer (1, 2, 4, 8).
// Pick an output and see every input it can "see": its receptive field grows exponentially with depth.
import { motion } from "framer-motion";
import { useMemo, useState } from "react";
import { Seg, useInView, useInterval, useWidth } from "./kit";
import { VisualProps } from "./types";

const N = 16;

export default function TcnDilation({ tourTarget, showFormula }: VisualProps) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const inView = useInView(ref);
  const [mode, setMode] = useState<"dilated" | "plain">("dilated");
  const [sel, setSel] = useState(N - 1);
  const [auto, setAuto] = useState(true);
  const dil = mode === "dilated" ? [1, 2, 4, 8] : [1, 1, 1, 1];
  const L = dil.length;
  useInterval(() => setSel((s) => (s + 1 < N ? s + 1 : 6)), 900, auto && inView && !tourTarget);

  // nodes reachable from the selected output, layer by layer (kernel size 2: t and t - d)
  const reach = useMemo(() => {
    const sets: Set<number>[] = Array.from({ length: L + 1 }, () => new Set());
    sets[L].add(sel);
    for (let l = L; l > 0; l--) sets[l].forEach((t) => { sets[l - 1].add(t); if (t - dil[l - 1] >= 0) sets[l - 1].add(t - dil[l - 1]); });
    return sets;
  }, [sel, dil, L]);
  const rf = 1 + dil.reduce((a, b) => a + b, 0);

  const H = 300, padX = 50, padY = 30;
  const x = (t: number) => padX + (t / (N - 1)) * (w - padX - 20);
  const y = (l: number) => H - padY - (l / L) * (H - 2 * padY);
  return (
    <div ref={ref}>
      <div className="viz-controls" data-tour="toggle">
        <Seg value={mode} onChange={(m) => setMode(m)} options={[{ value: "dilated", label: "Dilated (1, 2, 4, 8)" }, { value: "plain", label: "No dilation (1, 1, 1, 1)" }]} />
        <span className="viz-note">Click any top node to choose an output.</span>
      </div>
      <svg width={w} height={H}>
        <g data-tour="layers">
          {Array.from({ length: L }, (_, l) => Array.from({ length: N }, (_, t) => {
            const d = dil[l];
            const on = reach[l + 1].has(t);
            return [t, t - d].filter((s) => s >= 0).map((s) => (
              <motion.line key={`${l}-${t}-${s}`} x1={x(t)} y1={y(l + 1)} x2={x(s)} y2={y(l)} initial={false}
                animate={{ stroke: on ? "var(--accent)" : "var(--border)", strokeOpacity: on ? .9 : .6, strokeWidth: on ? 2.2 : 1 }} transition={{ duration: .3 }} />
            ));
          }))}
          {Array.from({ length: L }, (_, l) => <text key={l} x={6} y={y(l + 1) + 4} fontSize={10} fill="var(--text-3)">d={dil[l]}</text>)}
        </g>
        {Array.from({ length: L + 1 }, (_, l) => Array.from({ length: N }, (_, t) => {
          const on = reach[l].has(t);
          const isOut = l === L;
          return (
            <motion.circle key={`n${l}-${t}`} cx={x(t)} cy={y(l)} initial={false} animate={{ r: on ? 7 : 5, fill: on ? (l === 0 ? "var(--accent-2)" : "var(--accent)") : "var(--bg-elev)" }}
              stroke={on ? "none" : "var(--text-3)"} strokeWidth={1} style={{ cursor: isOut ? "pointer" : "default" }}
              onClick={isOut ? () => { setSel(t); setAuto(false); } : undefined} />
          );
        }))}
        <g data-tour="input"><text x={6} y={y(0) + 4} fontSize={10} fill="var(--text-3)">input</text></g>
        <g data-tour="output"><text x={6} y={y(L) - 12} fontSize={10} fill="var(--text-3)">output</text>
          <circle cx={x(sel)} cy={y(L)} r={11} fill="none" stroke="var(--accent)" strokeWidth={2} /></g>
        <g data-tour="causal">
          <line x1={x(sel) + 10} x2={x(sel) + 10} y1={y(L) + 10} y2={y(0) + 10} stroke="var(--bad)" strokeDasharray="4 4" opacity={sel < N - 1 ? .7 : 0} />
          {sel < N - 1 && <text x={x(sel) + 14} y={y(0) + 22} fontSize={10} fill="var(--bad)">future: never used</text>}
        </g>
      </svg>
      <div className="viz-stats" data-tour="receptive">
        <div className="viz-stat"><span className="v">{reach[0].size}</span><span className="l">inputs this output can see</span></div>
        <div className="viz-stat"><span className="v">{rf}</span><span className="l">receptive field (kernel 2, 4 layers)</span></div>
        {Boolean(showFormula) && <div className="viz-stat"><span className="v">1 + (k−1)·Σd = 1 + {dil.join("+")}</span><span className="l">formula</span></div>}
      </div>
    </div>
  );
}
