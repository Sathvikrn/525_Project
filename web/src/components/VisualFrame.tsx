// Wraps every visual: title bar with the "Explain" (guided tour) button and the "Code" button.
import { AnimatePresence, motion } from "framer-motion";
import { Suspense, useEffect, useRef, useState } from "react";
import { CodeRef, VisualSpec } from "../api";
import { VISUALS } from "../visuals/registry";
import CodeViewer from "./CodeViewer";
import { CodeIcon, InfoIcon } from "./Icons";
import Markdown from "./Markdown";
import Tour from "./Tour";

// First-visit hint: the first frame that mounts (on any page) explains the two buttons once. "Got it" or
// using either button dismisses it for good (stored in localStorage).
const HINT_KEY = "hlj-hint-frame-buttons";
let hintOwner: symbol | null = null;

function useFirstHint() {
  const [me] = useState(() => Symbol("frame"));
  const [show, setShow] = useState(false);
  useEffect(() => {
    let seen = true;
    try { seen = localStorage.getItem(HINT_KEY) === "1"; } catch { /* storage blocked: skip the hint */ }
    if (seen || hintOwner) return;
    hintOwner = me;
    setShow(true);
    return () => { if (hintOwner === me) hintOwner = null; };
  }, [me]);
  const dismiss = () => {
    try { localStorage.setItem(HINT_KEY, "1"); } catch { /* ignore */ }
    setShow(false);
  };
  return [show, dismiss] as const;
}

export function FrameButtons({ onInfo, onCode, infoActive }: { onInfo?: () => void; onCode?: () => void; infoActive?: boolean }) {
  const [hint, dismissHint] = useFirstHint();
  const showHint = hint && !!(onInfo || onCode);
  return (
    <div className="frame-btns">
      {onInfo && (
        <button className={`icon-btn small labeled ${infoActive ? "active" : ""}`} onClick={() => { dismissHint(); onInfo(); }}
          title="Explain this step by step" aria-label="Explain this step by step">
          <InfoIcon size={16} /><span className="btn-label">Explain</span>
        </button>
      )}
      {onCode && (
        <button className="icon-btn small labeled" onClick={() => { dismissHint(); onCode(); }}
          title="See how this is implemented in code" aria-label="Show code">
          <CodeIcon size={16} /><span className="btn-label">Code</span>
        </button>
      )}
      <AnimatePresence>
        {showHint && (
          <motion.div className="frame-hint" role="note" initial={{ opacity: 0, y: -6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -6 }}>
            <p>
              {onInfo && <>Tap <strong>Explain</strong> for a step-by-step walkthrough of this visual.</>}
              {onInfo && onCode && " "}
              {onCode && <>Tap <strong>Code</strong> to see how it is built.</>}
              {" "}Every visual on the site has {onInfo && onCode ? "these buttons" : "this button"}.
            </p>
            <button className="btn sm" onClick={dismissHint}>Got it</button>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

export default function VisualFrame({ spec, kind = "Visual" }: { spec: VisualSpec; kind?: string }) {
  const entry = VISUALS[spec.name];
  const bodyRef = useRef<HTMLDivElement>(null);
  const [touring, setTouring] = useState(false);
  const [step, setStep] = useState(0);
  const [showCode, setShowCode] = useState(false);
  if (!entry) return <div className="card vframe"><div className="empty">Unknown visual “{spec.name}”</div></div>;

  const title = spec.title ?? entry.title;
  const tour = spec.tour?.length ? spec.tour : [{ text: spec.caption ?? entry.title }];
  const refs: CodeRef[] = [...(spec.code ?? []), { label: "This visual (React)", path: entry.source }];
  const Comp = entry.component;
  const tourTarget = touring ? tour[step]?.target ?? null : null;

  return (
    <figure className={`card vframe ${spec.wide || entry.wide ? "breakout" : ""}`} style={{ margin: "0 0 2.2em" }}>
      <div className="vframe-head">
        <div style={{ flex: 1, minWidth: 0 }}>
          <div className="vframe-kind">{kind}</div>
          <div className="vframe-title">{title}</div>
        </div>
        <FrameButtons infoActive={touring} onInfo={() => { setStep(0); setTouring((t) => !t); }} onCode={() => setShowCode(true)} />
      </div>
      <div className="vframe-body" ref={bodyRef}>
        <Suspense fallback={<div className="empty">Loading visual…</div>}>
          <Comp {...(spec.props ?? {})} tourTarget={tourTarget} />
        </Suspense>
        {touring && <Tour steps={tour} container={bodyRef} step={step} setStep={setStep} onClose={() => setTouring(false)} />}
      </div>
      {spec.caption && <figcaption className="vframe-caption"><Markdown md={spec.caption} /></figcaption>}
      {showCode && <CodeViewer refs={refs} title={title} onClose={() => setShowCode(false)} />}
    </figure>
  );
}
