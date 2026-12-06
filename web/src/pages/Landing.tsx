// Landing page: project title, creators, a short description and the centred "Start journey" button.
import { motion } from "framer-motion";
import { useMemo } from "react";
import { useNavigate } from "react-router-dom";
import { ThemeToggle } from "../components/TopBar";
import { useApp } from "../state";
import { ArrowRight } from "../components/Icons";

// Ambient background: a sparse network whose nodes fire spikes that travel along the edges.
function SpikeField() {
  const nodes = useMemo(() => {
    let s = 7;
    const rnd = () => ((s = (s * 9301 + 49297) % 233280) / 233280);
    return Array.from({ length: 34 }, () => ({ x: rnd() * 100, y: rnd() * 100 }));
  }, []);
  const edges = useMemo(() => {
    const e: [number, number][] = [];
    nodes.forEach((a, i) => nodes.forEach((b, j) => {
      if (j > i && Math.hypot(a.x - b.x, a.y - b.y) < 19) e.push([i, j]);
    }));
    return e;
  }, [nodes]);
  return (
    <svg className="landing-bg" viewBox="0 0 100 100" preserveAspectRatio="xMidYMid slice" aria-hidden>
      {edges.map(([i, j], k) => (
        <line key={k} x1={nodes[i].x} y1={nodes[i].y} x2={nodes[j].x} y2={nodes[j].y} stroke="var(--border)" strokeWidth={0.15} />
      ))}
      {edges.filter((_, k) => k % 3 === 0).map(([i, j], k) => (
        <motion.circle key={`s${k}`} r={0.45} fill={k % 2 ? "var(--accent)" : "var(--accent-2)"}
          initial={{ cx: nodes[i].x, cy: nodes[i].y, opacity: 0 }}
          animate={{ cx: [nodes[i].x, nodes[j].x], cy: [nodes[i].y, nodes[j].y], opacity: [0, 1, 0] }}
          transition={{ duration: 2.2 + (k % 5) * .5, repeat: Infinity, delay: (k % 7) * .6, ease: "easeInOut" }} />
      ))}
      {nodes.map((n, i) => (
        <motion.circle key={`n${i}`} cx={n.x} cy={n.y} r={0.7} fill="var(--bg-elev)" stroke="var(--text-3)" strokeWidth={0.15}
          animate={{ r: [0.7, 0.95, 0.7] }} transition={{ duration: 3, repeat: Infinity, delay: (i % 9) * .4 }} />
      ))}
    </svg>
  );
}

export default function Landing() {
  const { site, read } = useApp();
  const nav = useNavigate();
  const fade = (d: number) => ({ initial: { opacity: 0, y: 16 }, animate: { opacity: 1, y: 0 }, transition: { delay: d, duration: .6, ease: [.22, .9, .3, 1] } });
  return (
    <main className="landing">
      <SpikeField />
      <div className="landing-theme"><ThemeToggle /></div>
      <div className="landing-inner">
        <motion.div className="eyebrow" {...fade(0)}>{site?.course ?? "Interactive learning journey"}</motion.div>
        <motion.h1 {...fade(.08)}>{site?.title ?? " "}</motion.h1>
        <motion.div className="creators" {...fade(.16)}>{site?.creators?.join(" · ")}</motion.div>
        <motion.p className="lead" {...fade(.24)}>{site?.description}</motion.p>
        <motion.div {...fade(.34)} style={{ display: "flex", justifyContent: "center" }}>
          <button className="btn primary start-btn" onClick={() => nav("/journey")}>
            {read.size ? "Continue journey" : "Start journey"} <ArrowRight />
          </button>
        </motion.div>
      </div>
    </main>
  );
}
