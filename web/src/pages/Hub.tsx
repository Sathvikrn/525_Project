// Journey map: the three levels as stations along a path. Only one level's stops are shown at a time, and levels
// the reader hasn't reached stay folded, so the journey never looks longer than the next step.
import { AnimatePresence, motion } from "framer-motion";
import { useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { ArrowRight, CheckIcon, LockIcon } from "../components/Icons";
import AccessCode from "../components/AccessCode";
import StickFigure from "../components/StickFigure";
import { SECTION_COLOR, useApp } from "../state";
import { STATIONS } from "./Landing";

const GROUP_FIG: Record<string, string> = {
  Foundations: "Standing", Models: "Walking", "Federated Learning": "Jogging", "Maths of the Models": "Sitting",
  Comparison: "Jogging", "What if…": "Stairs", Launchpad: "Kicking (Soccer)",
};

export default function Hub() {
  const { journey, isUnlocked, read, nextUnread, loadError, placement, score, pages, fullAccess } = useApp();
  const loc = useLocation() as { state?: { level?: string } };
  const nav = useNavigate();
  const sections = journey?.sections ?? [];
  let reachedIdx = 0; // the furthest level with an open page
  sections.forEach((s, i) => { if (s.pages.some((p) => isUnlocked(p.id))) reachedIdx = i; });
  const [picked, setPicked] = useState<string | null>(loc.state?.level ?? null);
  if (loadError) return <div className="page-wrap"><div className="content empty">Could not reach the backend: {loadError}</div></div>;
  if (!journey) return <div className="page-wrap"><div className="content empty">Loading…</div></div>;
  const level = picked ?? nextUnread?.section ?? placement ?? "beginner";
  const si = Math.max(0, sections.findIndex((s) => s.id === level));
  const sec = sections[si];
  const levelOpen = si <= reachedIdx;
  const readIn = (id: string) => sections.find((s) => s.id === id)?.pages.filter((p) => read.has(p.id)).length ?? 0;
  const groups = [...new Set(sec.pages.map((p) => p.group))];
  const placedIdx = placement ? sections.findIndex((x) => x.id === placement) : 0;

  return (
    <div className="hub">
      <div className="hub-rail">
        {STATIONS.map((st, i) => {
          const s = sections.find((x) => x.id === st.id);
          const total = s?.pages.length ?? 0;
          const done = readIn(st.id);
          const reached = i <= reachedIdx;
          const skipped = placedIdx > i;
          return (
            <button key={st.id} className={`hub-station ${level === st.id ? "on" : ""} ${reached ? "" : "fog"}`} onClick={() => setPicked(st.id)}
              style={{ ["--lvl" as string]: SECTION_COLOR[st.id] }}>
              <span className="hub-station-fig">
                {reached ? <StickFigure activity={st.act} size={40} ground={false} showWatch={false} running={level === st.id} color={SECTION_COLOR[st.id]} />
                  : <LockIcon size={20} />}
              </span>
              <span className="hub-station-txt">
                <span className="hub-station-n">Level {st.n}{skipped ? " · optional review" : ""}</span>
                <b>{st.title}</b>
                <span className="hub-station-bar"><i style={{ width: `${total ? (skipped ? 100 : (done / total) * 100) : 0}%` }} /></span>
                <span className="hub-station-meta">{reached ? `${done} / ${total} done` : "Opens after the level before"}</span>
              </span>
            </button>
          );
        })}
      </div>

      <AnimatePresence mode="wait">
        <motion.section key={sec.id} className="hub-level" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -8 }}>
          <div className="hub-level-head">
            <div>
              <h1 style={{ color: SECTION_COLOR[sec.id] }}>{STATIONS[si]?.title ?? sec.label}</h1>
              <p className="muted">{STATIONS[si]?.does.join(" · ")}</p>
            </div>
            <div className="hub-level-cta">
              {fullAccess && <span className="pill access-on">Full access (debug)</span>}
              {score != null && <span className="pill">Placement {score}/6 · {placement}</span>}
              {nextUnread && nextUnread.section === sec.id && (
                <button className="btn primary" onClick={() => nav(`/learn/${nextUnread.id}`)}>
                  {read.size ? "Continue" : "Begin"}: {nextUnread.title} <ArrowRight size={15} />
                </button>
              )}
              {!placement && !read.size && <Link className="btn" to="/check">Find my level</Link>}
            </div>
          </div>
          {!levelOpen ? (
            <div className="hub-fog card">
              <LockIcon size={28} />
              <p><b>{sec.pages.length} stops</b> wait here. They open when you finish <b>{sections[si - 1]?.label}</b>,
                or <Link to="/check">take the placement check</Link> to jump ahead.</p>
              <AccessCode goTo={null} />
            </div>
          ) : (
            <div className="hub-groups">
              {groups.map((g) => (
                <div key={g} className="hub-group">
                  <div className="hub-group-head">
                    <StickFigure activity={GROUP_FIG[g] ?? "Standing"} size={20} ground={false} showWatch={false} running={false} color="var(--text-3)" />
                    {g}
                  </div>
                  <div className="hub-stops">
                    {sec.pages.filter((p) => p.group === g).map((p) => {
                      const open = isUnlocked(p.id);
                      const done = read.has(p.id);
                      const isNext = nextUnread?.id === p.id;
                      const n = sec.pages.findIndex((x) => x.id === p.id) + 1;
                      const inner = (
                        <>
                          <span className="stop-n" style={{ background: done ? SECTION_COLOR[sec.id] : undefined, color: done ? "#fff" : undefined }}>
                            {done ? <CheckIcon size={12} /> : n}</span>
                          <span className="stop-t">{p.title}</span>
                          {!open && <LockIcon size={13} />}
                          {isNext && <span className="stop-next">next</span>}
                        </>
                      );
                      return open
                        ? <Link key={p.id} to={`/learn/${p.id}`} className={`hub-stop ${done ? "done" : ""} ${isNext ? "next" : ""}`}>{inner}</Link>
                        : <div key={p.id} className="hub-stop locked" title="Finish the stop before it to unlock">{inner}</div>;
                    })}
                  </div>
                </div>
              ))}
            </div>
          )}
        </motion.section>
      </AnimatePresence>
      {journey.errors.length > 0 && (
        <details className="card hub-errors">
          <summary>{journey.errors.length} content problem(s) (for authors; run python scripts/check_content.py)</summary>
          <ul>{journey.errors.map((e, i) => <li key={i}>{e.source}{e.page ? ` [${e.page}]` : ""}: {e.error}</li>)}</ul>
        </details>
      )}
      {pages.length === 0 && <div className="empty">No pages found.</div>}
    </div>
  );
}
