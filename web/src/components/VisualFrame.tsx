// Wraps every visual: title bar with the info (guided tour) button and the "<->" code button.
import { Suspense, useRef, useState } from "react";
import { CodeRef, VisualSpec } from "../api";
import { VISUALS } from "../visuals/registry";
import CodeViewer from "./CodeViewer";
import { CodeIcon, InfoIcon } from "./Icons";
import Markdown from "./Markdown";
import Tour from "./Tour";

export function FrameButtons({ onInfo, onCode, infoActive }: { onInfo?: () => void; onCode?: () => void; infoActive?: boolean }) {
  return (
    <>
      {onInfo && (
        <button className={`icon-btn small ${infoActive ? "active" : ""}`} onClick={onInfo} title="Explain this step by step" aria-label="Explain">
          <InfoIcon size={16} />
        </button>
      )}
      {onCode && (
        <button className="icon-btn small" onClick={onCode} title="See how this is implemented in code" aria-label="Show code"
          style={{ fontFamily: "var(--mono)" }}>
          <CodeIcon size={16} />
        </button>
      )}
    </>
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
