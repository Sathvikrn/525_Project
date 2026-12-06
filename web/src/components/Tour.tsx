// Step-by-step "info" tour over a visual. Each step may name a `target`: the element inside the visual with
// data-tour="<target>" is spotlighted (everything else dims) and an explanation card is placed next to it.
import { AnimatePresence, motion } from "framer-motion";
import { RefObject, useLayoutEffect, useState } from "react";
import { TourStep } from "../api";
import { ArrowLeft, ArrowRight, CloseIcon } from "./Icons";

type Rect = { x: number; y: number; w: number; h: number };

export default function Tour({ steps, container, step, setStep, onClose }: {
  steps: TourStep[]; container: RefObject<HTMLDivElement>; step: number; setStep: (n: number) => void; onClose: () => void;
}) {
  const [rect, setRect] = useState<Rect | null>(null);
  const [box, setBox] = useState({ w: 0, h: 0 });
  const s = steps[step];

  useLayoutEffect(() => {
    const root = container.current;
    if (!root) return;
    const measure = () => {
      const r0 = root.getBoundingClientRect();
      setBox({ w: r0.width, h: r0.height });
      const el = s?.target ? root.querySelector<Element>(`[data-tour="${s.target}"]`) : null;
      if (!el) { setRect(null); return; }
      const r = el.getBoundingClientRect();
      const pad = 6;
      setRect({ x: r.left - r0.left - pad, y: r.top - r0.top - pad, w: r.width + 2 * pad, h: r.height + 2 * pad });
    };
    measure();
    const id = window.setInterval(measure, 250); // targets inside animations may move
    window.addEventListener("resize", measure);
    return () => { window.clearInterval(id); window.removeEventListener("resize", measure); };
  }, [s, container]);

  if (!s) return null;
  // Card placement: below the spotlight if there is room, else above, else centred.
  const cardH = 150;
  let top = box.h / 2 - cardH / 2;
  let left = Math.max(12, box.w / 2 - 170);
  if (rect) {
    left = Math.min(Math.max(12, rect.x + rect.w / 2 - 170), Math.max(12, box.w - 352));
    if (rect.y + rect.h + cardH + 12 < box.h) top = rect.y + rect.h + 10;
    else if (rect.y - cardH - 10 > 0) top = rect.y - cardH - 10;
    else top = Math.max(12, Math.min(box.h - cardH - 12, rect.y + rect.h / 2 - cardH / 2));
  }
  return (
    <div className="tour-layer">
      {rect ? (
        <motion.div className="tour-hole" initial={false} animate={{ left: rect.x, top: rect.y, width: rect.w, height: rect.h }}
          transition={{ type: "spring", stiffness: 260, damping: 30 }} />
      ) : <div className="tour-dim" />}
      <AnimatePresence mode="wait">
        <motion.div key={step} className="tour-card" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0, top, left }}
          exit={{ opacity: 0 }} transition={{ duration: .25 }} style={{ top, left }}>
          {s.title && <h5>{s.title}</h5>}
          <p>{s.text}</p>
          <div className="tour-foot">
            <span className="count">{step + 1} / {steps.length}</span>
            <button className="icon-btn small" disabled={step === 0} onClick={() => setStep(step - 1)} aria-label="Previous step"><ArrowLeft size={14} /></button>
            {step < steps.length - 1
              ? <button className="btn primary sm" onClick={() => setStep(step + 1)}>Next <ArrowRight size={13} /></button>
              : <button className="btn primary sm" onClick={onClose}>Done</button>}
            <button className="icon-btn small" onClick={onClose} aria-label="Close tour"><CloseIcon size={14} /></button>
          </div>
        </motion.div>
      </AnimatePresence>
    </div>
  );
}
