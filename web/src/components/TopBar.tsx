// Fixed top bar: menu button (far left), the Beginner → Intermediate → Advanced progress bar, theme toggle.
import { motion, useSpring, useTransform } from "framer-motion";
import { useEffect, useRef, useState } from "react";
import { useApp } from "../state";
import { MenuIcon, MoonIcon, SunIcon } from "./Icons";
import MenuDrawer from "./MenuDrawer";

export function ThemeToggle() {
  const { theme, toggleTheme } = useApp();
  return (
    <button className="icon-btn" onClick={toggleTheme} title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
      aria-label="Toggle dark mode">
      {theme === "dark" ? <SunIcon /> : <MoonIcon />}
    </button>
  );
}

function ProgressBar() {
  const { journey, pages, progress } = useApp();
  const spring = useSpring(progress, { stiffness: 90, damping: 22, mass: 0.6 });
  useEffect(() => { spring.set(progress); }, [progress, spring]);
  const width = useTransform(spring, (v) => `${(v * 100).toFixed(2)}%`);
  const trackRef = useRef<HTMLDivElement>(null);
  const [trackW, setTrackW] = useState(0);
  useEffect(() => {
    const el = trackRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setTrackW(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const n = Math.max(1, pages.length);
  let acc = 0;
  const segs = (journey?.sections ?? []).map((s) => {
    const start = acc / n;
    acc += s.pages.length;
    return { id: s.id, label: s.label, start, end: acc / n };
  });
  return (
    <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(progress * 100)}>
      <div className="progress-track" ref={trackRef}>
        <motion.div className="progress-fill" style={{ width, overflow: "hidden", background: "none" }}>
          <div style={{ width: trackW || "100%", height: "100%",
            background: "linear-gradient(90deg, var(--beginner), var(--intermediate) 50%, var(--advanced))" }} />
        </motion.div>
      </div>
      {segs.slice(1).map((s) => <div key={s.id} className="progress-tick" style={{ left: `calc(${s.start * 100}% - 1px)` }} />)}
      <div className="progress-labels">
        {segs.map((s) => (
          <span key={s.id} className={progress >= s.start && progress > 0 ? "reached" : ""}
            style={{ left: `${((s.start + s.end) / 2) * 100}%` }}>{s.label}</span>
        ))}
      </div>
    </div>
  );
}

export default function TopBar() {
  const [open, setOpen] = useState(false);
  const { progress } = useApp();
  return (
    <>
      <header className="topbar">
        <button className={`icon-btn ${open ? "active" : ""}`} onClick={() => setOpen(true)} aria-label="Open menu" title="Visited pages">
          <MenuIcon />
        </button>
        <ProgressBar />
        <span className="progress-pct">{Math.round(progress * 100)}%</span>
        <ThemeToggle />
      </header>
      <MenuDrawer open={open} onClose={() => setOpen(false)} />
    </>
  );
}
