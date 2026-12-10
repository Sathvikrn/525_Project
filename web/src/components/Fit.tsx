// Shrinks its content (CSS zoom) until it fits the height of the parent, so a lesson step never needs a scrollbar.
// zoom, unlike transform: scale, re-lays out the content and keeps mouse positions right, so charts stay hoverable.
// Below `min` it stops shrinking and the box scrolls instead (text must stay readable). Off on narrow screens,
// where the slide stacks and the page scrolls normally.
import { ReactNode, useLayoutEffect, useRef } from "react";

export default function Fit({ min = .7, className = "", children }: { min?: number; className?: string; children: ReactNode }) {
  const outer = useRef<HTMLDivElement>(null);
  const inner = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const o = outer.current, i = inner.current, slot = o?.parentElement;
    if (!o || !i || !slot) return;
    const narrow = window.matchMedia("(max-width: 900px)");
    let pending = 0;
    const fit = () => {
      clearTimeout(pending);
      pending = window.setTimeout(() => {
        const z = Number(i.style.zoom || 1);
        // A formula wider than its box would get a sideways scrollbar: shrink that formula's font instead.
        // Always start again from the stylesheet size and measure real overflow (scrollWidth vs clientWidth),
        // so repeated checks give the same answer instead of shrinking a little more each time.
        // (The display-mode .katex element is full-width, so its own width says nothing about the formula.)
        i.querySelectorAll<HTMLElement>(".formula-body").forEach((e) => {
          e.style.fontSize = "";
          const pad = 40, sw = e.scrollWidth - pad, cw = e.clientWidth - pad;
          if (sw > cw + 1 && sw > 0) {
            e.style.fontSize = `${parseFloat(getComputedStyle(e).fontSize) * Math.max(.55, cw / sw) * .98}px`;
          }
        });
        // Narrow screens stack the slide and scroll the page normally: no zoom there.
        if (narrow.matches) { i.style.zoom = ""; i.style.width = ""; return; }
        const w0 = o.clientWidth, avail = slot.clientHeight - 2;
        if (!avail) return;
        const set = (zz: number, w: string) => { i.style.zoom = zz >= 1 ? "" : String(zz); i.style.width = zz >= 1 ? "" : w; };
        // 1) Fill the width: text and controls shrink and reflow into the extra room (forms gain columns).
        let zf = z;
        set(zf, "");
        for (let k = 0; k < 8 && o.scrollHeight > avail && zf > min; k++) {
          zf = Math.max(min, zf * avail / o.scrollHeight);
          set(zf, "");
        }
        if (o.scrollHeight <= avail) {
          // Fits: grow back toward 1 while it still fits (e.g. after the window got taller).
          for (let k = 0; k < 8 && zf < 1; k++) {
            const up = Math.min(1, zf * avail / o.scrollHeight);
            if (up - zf < .004) break;
            set(up, "");
            if (o.scrollHeight > avail) { set(zf, ""); break; }
            zf = up;
          }
          return;
        }
        // 2) Charts that keep their aspect ratio just grow taller as the box widens, so instead keep the
        //    box's width in the content's own pixels: everything scales evenly, like a picture.
        set(1, "");
        const natural = o.scrollHeight;
        set(Math.max(min, Math.min(1, avail / natural)), `${w0}px`);
      }, 0);
    };
    const ro = new ResizeObserver(fit);
    ro.observe(slot); ro.observe(i);
    // Formulas and charts render after mount (KaTeX, fonts, fetched data); re-check when they do.
    const mo = new MutationObserver(fit);
    mo.observe(i, { childList: true, subtree: true, characterData: true });
    const timers = [150, 600, 1500].map((ms) => window.setTimeout(fit, ms));
    document.fonts?.ready.then(fit);
    narrow.addEventListener("change", fit);
    return () => {
      ro.disconnect(); mo.disconnect(); timers.forEach(clearTimeout); clearTimeout(pending);
      narrow.removeEventListener("change", fit);
    };
  }, [min]);
  return <div ref={outer} className={className}><div ref={inner} className="fit-inner">{children}</div></div>;
}
