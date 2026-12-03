// One page of the journey. Renders the "topic" layout (Beginner outline) or a list of blocks, tracks how far
// the reader has scrolled (feeds the top progress bar) and unlocks the next page at the end.
import { motion } from "framer-motion";
import { useCallback, useEffect, useState } from "react";
import { Link, Navigate, useNavigate, useParams } from "react-router-dom";
import { api, Block, Page } from "../api";
import FormulaBlock from "../components/FormulaBlock";
import { ArrowLeft, ArrowRight, CheckIcon, LockIcon } from "../components/Icons";
import Markdown from "../components/Markdown";
import VisualFrame from "../components/VisualFrame";
import { SECTION_COLOR, useApp } from "../state";

const CALLOUT_ICON: Record<string, string> = { info: "💡", tip: "✅", warning: "⚠️", simulated: "🧪" };

export function ProsCons({ pros = [], cons = [] }: { pros?: string[]; cons?: string[] }) {
  if (!pros.length && !cons.length) return null;
  return (
    <div className="proscons block">
      <div className="card">
        <h3 style={{ color: "var(--good)" }}>Pros</h3>
        <ul>{pros.map((p, i) => <li key={i}><span className="mark" style={{ background: "var(--good)" }}>+</span><Markdown md={p} /></li>)}</ul>
      </div>
      <div className="card">
        <h3 style={{ color: "var(--bad)" }}>Cons</h3>
        <ul>{cons.map((p, i) => <li key={i}><span className="mark" style={{ background: "var(--bad)" }}>−</span><Markdown md={p} /></li>)}</ul>
      </div>
    </div>
  );
}

function BlockView({ b }: { b: Block }) {
  switch (b.type) {
    case "text": return <div className="block"><Markdown md={b.md} /></div>;
    case "callout":
      return (
        <div className={`callout ${b.tone ?? "info"} block`}>
          <span className="ico">{CALLOUT_ICON[b.tone ?? "info"]}</span>
          <div>{b.title && <strong>{b.title}</strong>}<Markdown md={b.md} /></div>
        </div>
      );
    case "pros_cons": return <ProsCons pros={b.pros} cons={b.cons} />;
    case "visual": return <VisualFrame spec={b} />;
    case "formula": return <FormulaBlock b={b} />;
    default: return null;
  }
}

function TopicLayout({ p }: { p: Page }) {
  return (
    <>
      <ProsCons pros={p.pros} cons={p.cons} />
      <h2>How it works</h2>
      <div className="block"><Markdown md={p.description} /></div>
      {p.visual && <VisualFrame spec={p.visual} />}
      {p.details && <><h2>Where it's used and its limits</h2><div className="block"><Markdown md={p.details} /></div></>}
      {p.visual_description && <><h2>About the visual</h2><div className="block"><Markdown md={p.visual_description} /></div></>}
    </>
  );
}

export default function LessonPage() {
  const { pageId = "" } = useParams();
  const { pages, journey, isUnlocked, markVisited, markRead, read, setCurrent } = useApp();
  const [page, setPage] = useState<Page | null>(null);
  const [error, setError] = useState<string | null>(null);
  const nav = useNavigate();
  const idx = pages.findIndex((p) => p.id === pageId);
  const prev = idx > 0 ? pages[idx - 1] : null;
  const next = idx >= 0 && idx < pages.length - 1 ? pages[idx + 1] : null;
  const unlocked = journey ? isUnlocked(pageId) : true;
  const isRead = read.has(pageId);

  useEffect(() => {
    setPage(null); setError(null);
    window.scrollTo({ top: 0, behavior: "auto" });
    api<Page>(`/api/pages/${pageId}`).then(setPage, (e) => setError(String(e.message ?? e)));
  }, [pageId]);

  useEffect(() => {
    if (journey && unlocked && idx >= 0) markVisited(pageId);
  }, [journey, unlocked, idx, pageId, markVisited]);

  // Scroll tracking → progress bar; reaching the end marks the page read.
  const measure = useCallback(() => {
    if (!page) return;
    const doc = document.documentElement;
    const max = doc.scrollHeight - window.innerHeight;
    const frac = max <= 4 ? 1 : window.scrollY / max;
    setCurrent(pageId, frac);
    if (frac >= 0.985) markRead(pageId);
  }, [page, pageId, setCurrent, markRead]);

  useEffect(() => {
    if (!page) return;
    let raf = 0;
    const onScroll = () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(measure); };
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    const ro = new ResizeObserver(onScroll);
    ro.observe(document.body);
    const t = window.setTimeout(measure, 600); // after lazy visuals have rendered
    return () => {
      window.removeEventListener("scroll", onScroll); window.removeEventListener("resize", onScroll);
      ro.disconnect(); cancelAnimationFrame(raf); window.clearTimeout(t);
    };
  }, [page, measure]);
  useEffect(() => () => setCurrent(null), [setCurrent]);

  if (journey && idx < 0) return <Navigate to="/journey" replace />;
  if (journey && !unlocked) {
    return (
      <div className="page-wrap"><div className="content" style={{ textAlign: "center", paddingTop: 60 }}>
        <LockIcon size={36} />
        <h2>This page is still locked</h2>
        <p style={{ color: "var(--text-2)" }}>The journey is linear: finish <b>{prev?.title}</b> first.</p>
        <Link className="btn primary" to="/journey">Back to main menu</Link>
      </div></div>
    );
  }
  if (error) return <div className="page-wrap"><div className="content empty">Could not load this page: {error}</div></div>;
  if (!page) return <div className="page-wrap"><div className="content empty">Loading…</div></div>;

  const sectionLabel = journey?.sections.find((s) => s.id === page.section)?.label ?? page.section;
  return (
    <div className="page-wrap">
      <motion.article className="content" key={page.id} initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: .45 }}>
        <header className="page-head">
          <div className="crumb" style={{ color: SECTION_COLOR[page.section] }}>{sectionLabel} · {page.group}</div>
          <h1>{page.title}</h1>
          {page.subtitle && <p className="subtitle">{page.subtitle}</p>}
        </header>
        {page.layout === "topic" ? <TopicLayout p={page} /> : (page.blocks ?? []).map((b, i) => <BlockView key={i} b={b} />)}
        <div className="end-sentinel" />
        <nav className="page-nav">
          {prev ? <Link className="btn" to={`/learn/${prev.id}`}><ArrowLeft size={15} /> {prev.title}</Link> : <Link className="btn" to="/journey">Main menu</Link>}
          <div style={{ textAlign: "right" }}>
            {next ? (
              <button className="btn primary" disabled={!isRead} onClick={() => nav(`/learn/${next.id}`)}>
                {isRead ? <>Next: {next.title} <ArrowRight size={15} /></> : <><LockIcon size={14} /> Scroll to the end to unlock</>}
              </button>
            ) : (
              <button className="btn primary" disabled={!isRead} onClick={() => nav("/journey")}>
                <CheckIcon size={15} /> Finish journey
              </button>
            )}
          </div>
        </nav>
      </motion.article>
    </div>
  );
}
