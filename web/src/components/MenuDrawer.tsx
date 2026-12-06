// Left drawer: jump back to any page you've already visited (strictly linear journey, so unvisited
// pages aren't listed), plus the main menu and a progress reset.
import { AnimatePresence, motion } from "framer-motion";
import { useEffect } from "react";
import { Link, useNavigate } from "react-router-dom";
import { SECTION_COLOR, useApp } from "../state";
import { CheckIcon, CloseIcon, MapIcon, ResetIcon } from "./Icons";

export default function MenuDrawer({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { journey, visited, read, currentId, reset, nextUnread } = useApp();
  const nav = useNavigate();
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);

  return (
    <AnimatePresence>
      {open && (
        <>
          <motion.div className="drawer-backdrop" onClick={onClose} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} />
          <motion.nav className="drawer" initial={{ x: "-100%" }} animate={{ x: 0 }} exit={{ x: "-100%" }}
            transition={{ type: "spring", stiffness: 320, damping: 34 }} aria-label="Visited pages">
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
              <strong>Your journey</strong>
              <button className="icon-btn small" onClick={onClose} aria-label="Close menu"><CloseIcon size={16} /></button>
            </div>
            <Link to="/journey" className="drawer-link" onClick={onClose} style={{ marginTop: 12 }}><MapIcon size={16} /> Main menu</Link>
            {nextUnread && (
              <Link to={`/learn/${nextUnread.id}`} className="drawer-link" onClick={onClose}>
                <span className="dot" style={{ background: "var(--accent)" }} /> Continue: {nextUnread.title}
              </Link>
            )}
            {journey?.sections.map((s) => {
              const pages = s.pages.filter((p) => visited.has(p.id));
              return (
                <div key={s.id}>
                  <h4 style={{ color: SECTION_COLOR[s.id] }}>{s.label}</h4>
                  {pages.length === 0 && <div className="lock-note" style={{ padding: "0 .7em" }}>Not visited yet</div>}
                  {pages.map((p) => (
                    <Link key={p.id} to={`/learn/${p.id}`} onClick={onClose} className={`drawer-link ${p.id === currentId ? "current" : ""}`}>
                      <span className="dot" style={{ background: SECTION_COLOR[s.id] }} />
                      <span style={{ flex: 1 }}>{p.title}</span>
                      {read.has(p.id) && <span style={{ color: "var(--good)" }}><CheckIcon size={15} /></span>}
                    </Link>
                  ))}
                </div>
              );
            })}
            <div style={{ flex: 1 }} />
            <button className="btn ghost sm" style={{ marginTop: 24, alignSelf: "flex-start" }}
              onClick={() => { if (confirm("Reset all reading progress? Pages will lock again.")) { reset(); onClose(); nav("/journey"); } }}>
              <ResetIcon size={14} /> Reset progress
            </button>
          </motion.nav>
        </>
      )}
    </AnimatePresence>
  );
}
