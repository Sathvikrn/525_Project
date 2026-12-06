// Main menu: the three stages as a roadmap. Pages unlock one by one (strictly linear).
import { motion } from "framer-motion";
import { Link } from "react-router-dom";
import { CheckIcon, LockIcon, ArrowRight } from "../components/Icons";
import { SECTION_COLOR, useApp } from "../state";

const STAGE_BLURB: Record<string, string> = {
  beginner: "The big ideas behind each topic, with animations: no maths needed.",
  intermediate: "The formulas that make each model tick, our trained models head-to-head, and what happens when things go wrong.",
  advanced: "Your launchpad: change the code and the settings, then train models on your own machine.",
};

export default function Hub() {
  const { journey, isUnlocked, read, nextUnread, loadError } = useApp();
  if (loadError) return <div className="page-wrap"><div className="content empty">Could not reach the backend: {loadError}</div></div>;
  if (!journey) return <div className="page-wrap"><div className="content empty">Loading…</div></div>;
  let idx = 0;
  return (
    <div className="page-wrap">
      <div className="wide" style={{ maxWidth: 1040 }}>
        <div className="page-head">
          <div className="crumb" style={{ color: "var(--accent)" }}>Main menu</div>
          <h1>Your learning journey</h1>
          <p className="subtitle">Work through the pages in order. Each one unlocks when you reach the end of the page before it,
            and the bar at the top fills as you read.</p>
          {nextUnread && (
            <Link to={`/learn/${nextUnread.id}`} className="btn primary" style={{ marginTop: 8 }}>
              {read.size ? "Continue" : "Begin"}: {nextUnread.title} <ArrowRight size={16} />
            </Link>
          )}
          {!nextUnread && <div className="callout tip" style={{ marginTop: 8 }}><span className="ico">🎉</span><div>You've completed the whole journey. Revisit any page below.</div></div>}
        </div>
        {journey.sections.map((s) => (
          <section key={s.id} className="hub-stage">
            <div className="hub-stage-head">
              <h2 style={{ color: SECTION_COLOR[s.id] }}>{s.label}</h2>
              <span className="lock-note">{s.pages.filter((p) => read.has(p.id)).length} / {s.pages.length} read</span>
            </div>
            <p style={{ color: "var(--text-2)", marginTop: "-.4em" }}>{STAGE_BLURB[s.id]}</p>
            <div className="hub-grid">
              {s.pages.map((p) => {
                const open = isUnlocked(p.id);
                const done = read.has(p.id);
                const i = idx++;
                const inner = (
                  <>
                    <span className="grp">{p.group}</span>
                    <span className="ttl">{p.title}</span>
                    <span className="state" style={{ color: done ? "var(--good)" : "var(--text-3)" }}>
                      {done ? <CheckIcon size={16} /> : open ? null : <LockIcon size={15} />}
                    </span>
                    <span style={{ flex: 1 }} />
                    <span style={{ height: 3, borderRadius: 3, background: done ? SECTION_COLOR[s.id] : "var(--bg-sunk)" }} />
                  </>
                );
                return (
                  <motion.div key={p.id} initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: Math.min(i * .03, .6) }}>
                    {open
                      ? <Link to={`/learn/${p.id}`} className="card hub-card">{inner}</Link>
                      : <div className="card hub-card locked" title="Finish the previous page to unlock">{inner}</div>}
                  </motion.div>
                );
              })}
            </div>
          </section>
        ))}
        {journey.errors.length > 0 && (
          <details className="card" style={{ padding: "14px 18px", marginTop: 30 }}>
            <summary style={{ cursor: "pointer", fontWeight: 700, color: "var(--warn)" }}>
              {journey.errors.length} content problem(s) (for authors; run python scripts/check_content.py)
            </summary>
            <ul style={{ fontSize: ".85rem", fontFamily: "var(--mono)" }}>
              {journey.errors.map((e, i) => <li key={i}>{e.source}{e.page ? ` [${e.page}]` : ""}: {e.error}</li>)}
            </ul>
          </details>
        )}
      </div>
    </div>
  );
}
