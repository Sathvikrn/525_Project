// One stop of the journey, shown as a short deck of full-screen steps instead of one long scrolling page.
// Each step pairs the words (left) with the thing to look at (right): a visual or a formula. Back/Next buttons
// and the arrow keys move between steps; reaching the last step marks the stop as done and unlocks the next one.
import { AnimatePresence, motion } from "framer-motion";
import { useEffect, useMemo, useState } from "react";
import { Link, Navigate, useNavigate, useParams } from "react-router-dom";
import { api, Block, Page } from "../api";
import Fit from "../components/Fit";
import AccessCode from "../components/AccessCode";
import FormulaBlock from "../components/FormulaBlock";
import { ArrowLeft, ArrowRight, CheckIcon, LockIcon } from "../components/Icons";
import Markdown from "../components/Markdown";
import VisualFrame from "../components/VisualFrame";
import { VISUALS } from "../visuals/registry";
import { SECTION_COLOR, useApp } from "../state";

const CALLOUT_ICON: Record<string, string> = { info: "💡", tip: "✅", warning: "⚠️", simulated: "🧪" };

export function ProsCons({ pros = [], cons = [] }: { pros?: string[]; cons?: string[] }) {
  if (!pros.length && !cons.length) return null;
  return (
    <div className="proscons block">
      <div className="card">
        <h3 style={{ color: "var(--good)" }}>Strengths</h3>
        <ul>{pros.map((p, i) => <motion.li key={i} initial={{ opacity: 0, x: -8 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: i * .08 }}>
          <span className="mark" style={{ background: "var(--good)" }}>+</span><Markdown md={p} /></motion.li>)}</ul>
      </div>
      <div className="card">
        <h3 style={{ color: "var(--bad)" }}>Limits</h3>
        <ul>{cons.map((p, i) => <motion.li key={i} initial={{ opacity: 0, x: -8 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: .2 + i * .08 }}>
          <span className="mark" style={{ background: "var(--bad)" }}>−</span><Markdown md={p} /></motion.li>)}</ul>
      </div>
    </div>
  );
}

function NoteView({ b }: { b: Block }) {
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
    default: return null;
  }
}

type MainBlock = Extract<Block, { type: "visual" }> | Extract<Block, { type: "formula" }>;
type Step = { title: string; notes: Block[]; main?: MainBlock; extra?: string };

// Rough reading length of some note blocks, in characters.
const size = (bs: Block[]) => bs.reduce((n, b) => n + (b.type === "pros_cons" ? 140 * ((b.pros?.length ?? 0) + (b.cons?.length ?? 0))
  : "md" in b ? (b.md ?? "").length + 60 : 200), 0);
const BESIDE = 640;   // what fits next to a visual
const ALONE = 1500;   // what fits on a full-width words-only step

// Markdown split at blank lines; a list stays with the line before it (its heading or intro).
const paragraphs = (md: string) => md.split(/\n\s*\n/).map((t) => t.trim()).filter(Boolean)
  .reduce<string[]>((a, t) => (a.length && /^(\d+\.|[-*])\s/.test(t) ? [...a.slice(0, -1), `${a[a.length - 1]}\n\n${t}`] : [...a, t]), []);

// Long words before a visual: the earlier blocks get their own full-width step(s), so the visual's step stays short.
function splitLead(notes: Block[], title: string): { lead: Step[]; keep: Block[] } {
  if (size(notes) <= BESIDE) return { lead: [], keep: notes };
  // Long text blocks are split into paragraphs first, so even a single block can be divided.
  notes = notes.flatMap((b): Block[] => (b.type === "text" ? paragraphs(b.md).map((md) => ({ type: "text", md })) : [b]));
  if (notes.length < 2) return { lead: [], keep: notes };
  let k = notes.length - 1;
  while (k > 1 && size(notes.slice(k - 1)) <= BESIDE) k--;
  const lead: Step[] = [];
  let chunk: Block[] = [];
  for (const b of notes.slice(0, k)) {
    if (chunk.length && size([...chunk, b]) > ALONE) { lead.push({ title, notes: chunk }); chunk = []; }
    chunk.push(b);
  }
  if (chunk.length) lead.push({ title, notes: chunk });
  return { lead, keep: notes.slice(k) };
}

// Turn a page into steps: every visual/formula starts a step and takes the words written just before it.
function toSteps(p: Page): Step[] {
  if (p.layout === "topic") {
    const { lead, keep } = splitLead([{ type: "text", md: p.description ?? "" }], "The big idea");
    const s: Step[] = [...lead, { title: lead.length ? "See it" : "The big idea", notes: keep,
      main: p.visual ? { type: "visual" as const, ...p.visual } : undefined, extra: p.visual_description }];
    if (p.pros?.length || p.cons?.length) s.push({ title: "Strengths and limits", notes: [{ type: "pros_cons", pros: p.pros, cons: p.cons }] });
    if (p.details) s.push({ title: "In the real world", notes: [{ type: "text", md: p.details }] });
    return s;
  }
  const steps: Step[] = [];
  let notes: Block[] = [];
  for (const b of p.blocks ?? []) {
    if (b.type === "visual" || b.type === "formula") {
      const title = b.title ?? (b.type === "visual" ? VISUALS[b.name]?.title : undefined) ?? "Take a look";
      const { lead, keep } = splitLead(notes, steps.length ? "Before the next view" : "The setup");
      if (b.type === "formula" && b.visual) {
        // A formula and its playground stacked are too tall for one screen: the playground gets the next step.
        const { visual, ...formula } = b;
        steps.push(...lead, { title, notes: keep, main: formula },
          { title: `Try it: ${visual.title ?? VISUALS[visual.name]?.title ?? title}`, notes: [], main: { type: "visual", ...visual } });
      } else steps.push(...lead, { title, notes: keep, main: b });
      notes = [];
    } else notes.push(b);
  }
  if (notes.length) {
    // Trailing words: their own step if substantial, otherwise tucked under the last step.
    if (steps.length && size(notes) < 420) steps[steps.length - 1].notes.push(...notes);
    else steps.push({ title: steps.length ? "Takeaways" : p.title, notes });
  }
  return steps.length ? steps : [{ title: p.title, notes: [] }];
}

export default function LessonPage() {
  const { pageId = "" } = useParams();
  const { pages, journey, isUnlocked, markVisited, markRead, setCurrent } = useApp();
  const [page, setPage] = useState<Page | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [step, setStep] = useState(0);
  const nav = useNavigate();
  const idx = pages.findIndex((p) => p.id === pageId);
  const prev = idx > 0 ? pages[idx - 1] : null;
  const next = idx >= 0 && idx < pages.length - 1 ? pages[idx + 1] : null;
  const unlocked = journey ? isUnlocked(pageId) : true;
  const steps = useMemo(() => (page ? toSteps(page) : []), [page]);
  const last = step >= steps.length - 1;

  useEffect(() => {
    setPage(null); setError(null); setStep(0);
    api<Page>(`/api/pages/${pageId}`).then(setPage, (e) => setError(String(e.message ?? e)));
  }, [pageId]);
  useEffect(() => { if (journey && unlocked && idx >= 0) markVisited(pageId); }, [journey, unlocked, idx, pageId, markVisited]);
  useEffect(() => {
    if (!steps.length) return;
    setCurrent(pageId, (step + 1) / steps.length);
    if (step >= steps.length - 1) markRead(pageId);
  }, [step, steps.length, pageId, setCurrent, markRead]);
  useEffect(() => () => setCurrent(null), [setCurrent]);

  const go = (d: number) => {
    if (d > 0 && last) { nav(next ? `/learn/${next.id}` : "/journey"); return; }
    if (d < 0 && step === 0) { if (prev) nav(`/learn/${prev.id}`); return; }
    setStep((s) => Math.max(0, Math.min(steps.length - 1, s + d)));
  };
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (t && ["INPUT", "SELECT", "TEXTAREA"].includes(t.tagName)) return;
      if (document.querySelector(".modal-backdrop")) return;
      if (e.key === "ArrowRight") go(1);
      if (e.key === "ArrowLeft") go(-1);
    };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  });

  if (journey && idx < 0) return <Navigate to="/journey" replace />;
  if (journey && !unlocked) {
    return (
      <div className="page-wrap"><div className="content" style={{ textAlign: "center", paddingTop: 60 }}>
        <LockIcon size={36} />
        <h2>This stop is still locked</h2>
        <p style={{ color: "var(--text-2)" }}>Finish <b>{prev?.title}</b> first, or take the placement check to jump ahead.</p>
        <Link className="btn primary" to="/journey">Journey map</Link> <Link className="btn" to="/check">Placement check</Link>
        <AccessCode goTo={null} />
      </div></div>
    );
  }
  if (error) return <div className="page-wrap"><div className="content empty">Could not load this page: {error}</div></div>;
  if (!page) return <div className="page-wrap"><div className="content empty">Loading…</div></div>;

  const sectionLabel = journey?.sections.find((s) => s.id === page.section)?.label ?? page.section;
  const st = steps[step];
  const wideMain = st.main?.type === "visual" && (st.main.wide || VISUALS[st.main.name]?.wide);
  const nextLevel = next && next.section !== page.section ? journey?.sections.find((s) => s.id === next.section)?.label : null;
  return (
    <div className="lesson">
      <header className="lesson-head">
        <div className="crumb" style={{ color: SECTION_COLOR[page.section] }}>{sectionLabel} · {page.group}</div>
        <h1>{page.title}</h1>
        {page.subtitle && <p className="subtitle">{page.subtitle}</p>}
      </header>
      <AnimatePresence mode="wait">
        <motion.section key={`${page.id}-${step}`}
          className={`slide ${st.main ? "" : "notes-only"} ${wideMain ? "wide-main" : ""} ${st.notes.length ? "" : "main-only"}`}
          initial={{ opacity: 0, x: 30 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: -30 }} transition={{ duration: .28 }}>
          {st.notes.length > 0 && (
            <Fit className="slide-notes" min={.78}>
              <div className="slide-kicker">Step {step + 1} of {steps.length} · {st.title}</div>
              {st.notes.map((b, i) => <NoteView key={i} b={b} />)}
            </Fit>
          )}
          {st.main && (
            <Fit className="slide-main" min={.6}>
              {!st.notes.length && <div className="slide-kicker">Step {step + 1} of {steps.length}</div>}
              {st.main.type === "visual" ? <VisualFrame spec={st.main} /> : <FormulaBlock b={st.main} />}
              {st.extra && <details className="slide-extra"><summary>What am I looking at?</summary><Markdown md={st.extra} /></details>}
            </Fit>
          )}
        </motion.section>
      </AnimatePresence>
      <nav className="lesson-nav">
        <button className="btn" onClick={() => go(-1)} disabled={step === 0 && !prev}>
          <ArrowLeft size={15} /> {step === 0 ? "Previous stop" : "Back"}
        </button>
        <div className="lesson-dots">
          {steps.map((s, i) => (
            <button key={i} className={`ldot ${i === step ? "now" : ""} ${i < step ? "past" : ""}`} onClick={() => setStep(i)}
              title={s.title} aria-label={`Step ${i + 1}: ${s.title}`} style={{ ["--lvl" as string]: SECTION_COLOR[page.section] }} />
          ))}
          <Link to="/journey" className="lesson-map">Map</Link>
        </div>
        <button className="btn primary" onClick={() => go(1)}>
          {!last ? <>Next <ArrowRight size={15} /></>
            : nextLevel ? <>🎉 Level done: on to {nextLevel} <ArrowRight size={15} /></>
            : next ? <>Next stop: {next.title} <ArrowRight size={15} /></>
            : <><CheckIcon size={15} /> Finish journey</>}
        </button>
      </nav>
    </div>
  );
}
