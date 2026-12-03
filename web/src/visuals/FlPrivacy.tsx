// Beginner · Federated learning: a server and five private clients (smartwatches). Each round the global
// model goes out, clients train on their own data, and only model updates come back to be averaged.
// "Try to peek" shows that raw data never leaves a device.
import { AnimatePresence, motion } from "framer-motion";
import { useState } from "react";
import { PlayControls, useInView, useInterval, useWidth } from "./kit";
import { VisualProps } from "./types";

const K = 5;
const PHASES = ["Server sends the global model", "Clients train on their own data", "Clients send back model updates only", "Server averages the updates"];

export default function FlPrivacy({ tourTarget }: VisualProps) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const inView = useInView(ref);
  const [tick, setTick] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [peek, setPeek] = useState<number | null>(null);
  useInterval(() => setTick((t) => t + 1), 110, playing && inView && !tourTarget);

  const PER = 22;
  const phase = Math.floor(tick / PER) % 4;
  const f = (tick % PER) / PER;
  const round = Math.floor(tick / (PER * 4)) + 1;
  const acc = Math.min(.93, .35 + .58 * (1 - Math.exp(-(round - 1 + (phase === 3 ? f : 0)) / 3)));

  const H = 380;
  const server = { x: w / 2, y: 62 };
  const client = (i: number) => ({ x: w * (0.1 + 0.8 * (i / (K - 1))), y: 270 });
  const along = (a: { x: number; y: number }, b: { x: number; y: number }, t: number) => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });

  return (
    <div ref={ref}>
      <PlayControls playing={playing} setPlaying={setPlaying} onReset={() => setTick(0)}>
        <button className="btn sm" onClick={() => { setPeek(Math.floor(Math.random() * K)); setTimeout(() => setPeek(null), 2200); }}>🕵️ Try to peek at a client's data</button>
        <span style={{ flex: 1 }} />
        <span className="badge" data-tour="round">round {round} · global accuracy {(acc * 100).toFixed(0)}%</span>
      </PlayControls>
      <svg width={w} height={H}>
        {Array.from({ length: K }, (_, i) => <line key={i} x1={server.x} y1={server.y + 30} x2={client(i).x} y2={client(i).y - 36} stroke="var(--border)" strokeDasharray="4 5" />)}
        {/* server */}
        <g data-tour="server">
          <motion.rect x={server.x - 70} y={server.y - 34} width={140} height={68} rx={14} fill="var(--bg-elev)" stroke="var(--accent)" strokeWidth={2}
            animate={{ scale: phase === 3 ? [1, 1.05, 1] : 1 }} transition={{ duration: .8, repeat: phase === 3 ? Infinity : 0 }} style={{ originX: `${server.x}px`, originY: `${server.y}px` }} />
          <text x={server.x} y={server.y - 8} textAnchor="middle" fontSize={13} fontWeight={800} fill="var(--text)">Server</text>
          <text x={server.x} y={server.y + 12} textAnchor="middle" fontSize={11} fill="var(--text-2)">global model</text>
          {phase === 3 && <text x={server.x} y={server.y + 52} textAnchor="middle" fontSize={11} fontWeight={700} fill="var(--accent)">w = Σ (nₖ/n) · wₖ</text>}
        </g>
        {/* packets */}
        <g data-tour="updates">
          {phase === 0 && Array.from({ length: K }, (_, i) => {
            const p = along({ x: server.x, y: server.y + 34 }, { x: client(i).x, y: client(i).y - 38 }, f);
            return <g key={i}><rect x={p.x - 13} y={p.y - 9} width={26} height={18} rx={5} fill="var(--accent)" /><text x={p.x} y={p.y + 4} textAnchor="middle" fontSize={9} fill="#fff" fontWeight={800}>w</text></g>;
          })}
          {phase === 2 && Array.from({ length: K }, (_, i) => {
            const p = along({ x: client(i).x, y: client(i).y - 38 }, { x: server.x, y: server.y + 34 }, f);
            return <g key={i}><rect x={p.x - 15} y={p.y - 9} width={30} height={18} rx={5} fill="var(--c2)" /><text x={p.x} y={p.y + 4} textAnchor="middle" fontSize={9} fill="#fff" fontWeight={800}>Δw{i + 1}</text></g>;
          })}
        </g>
        {/* clients */}
        <g data-tour="clients">
          {Array.from({ length: K }, (_, i) => {
            const c = client(i);
            const training = phase === 1;
            return (
              <g key={i}>
                <rect x={c.x - 22} y={c.y - 36} width={44} height={52} rx={12} fill="var(--bg-elev)" stroke={training ? "var(--accent-2)" : "var(--text-3)"} strokeWidth={2} />
                <rect x={c.x - 9} y={c.y - 46} width={18} height={10} rx={3} fill="var(--text-3)" opacity={.5} />
                <rect x={c.x - 9} y={c.y + 16} width={18} height={10} rx={3} fill="var(--text-3)" opacity={.5} />
                {training ? (
                  <motion.circle cx={c.x} cy={c.y - 10} r={11} fill="none" stroke="var(--accent-2)" strokeWidth={3} strokeDasharray="50 20"
                    animate={{ rotate: 360 }} transition={{ duration: 1.2, repeat: Infinity, ease: "linear" }} style={{ originX: `${c.x}px`, originY: `${c.y - 10}px` }} />
                ) : <text x={c.x} y={c.y - 6} textAnchor="middle" fontSize={16}>⌚</text>}
                <text x={c.x} y={c.y + 42} textAnchor="middle" fontSize={11} fontWeight={700} fill="var(--text-2)">client {i + 1}</text>
              </g>
            );
          })}
        </g>
        <g data-tour="data">
          {Array.from({ length: K }, (_, i) => {
            const c = client(i);
            return (
              <g key={i}>
                <ellipse cx={c.x} cy={c.y + 62} rx={20} ry={6} fill="var(--c3)" fillOpacity={.35} />
                <rect x={c.x - 20} y={c.y + 62} width={40} height={22} fill="var(--c3)" fillOpacity={.25} />
                <ellipse cx={c.x} cy={c.y + 84} rx={20} ry={6} fill="var(--c3)" fillOpacity={.45} />
                <text x={c.x} y={c.y + 79} textAnchor="middle" fontSize={11}>🔒</text>
              </g>
            );
          })}
          <text x={w / 2} y={H - 6} textAnchor="middle" fontSize={11} fill="var(--text-3)">private sensor data: stays on each device</text>
        </g>
        <AnimatePresence>
          {peek !== null && (
            <motion.g key="peek" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
              <motion.circle r={8} fill="var(--bad)" initial={{ cx: client(peek).x, cy: client(peek).y + 64 }}
                animate={{ cx: client(peek).x, cy: [client(peek).y + 64, client(peek).y + 30, client(peek).y + 64] }} transition={{ duration: 1.1 }} />
              <rect x={client(peek).x - 92} y={client(peek).y - 100} width={184} height={42} rx={10} fill="var(--bg-elev)" stroke="var(--bad)" />
              <text x={client(peek).x} y={client(peek).y - 83} textAnchor="middle" fontSize={11} fontWeight={800} fill="var(--bad)">Blocked!</text>
              <text x={client(peek).x} y={client(peek).y - 67} textAnchor="middle" fontSize={10} fill="var(--text-2)">raw data never leaves the watch</text>
            </motion.g>
          )}
        </AnimatePresence>
      </svg>
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
        {PHASES.map((p, i) => <span key={p} className="badge" style={i === phase ? { background: "var(--accent)", color: "#fff" } : undefined}>{i + 1}. {p}</span>)}
      </div>
    </div>
  );
}
