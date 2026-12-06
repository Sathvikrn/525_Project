// An interactive formula. Variables tagged in the TeX with \v{id}{symbol} are linked to the variable table:
// hover either one to highlight both. The info button opens the table (meaning, learned vs. defined, typical
// range); the code button shows where the formula is implemented. An optional attached visual sits below.
import { AnimatePresence, motion } from "framer-motion";
import { useEffect, useMemo, useRef, useState } from "react";
import { Block, CodeRef } from "../api";
import CodeViewer from "./CodeViewer";
import Markdown, { tex } from "./Markdown";
import VisualFrame, { FrameButtons } from "./VisualFrame";

type FormulaB = Extract<Block, { type: "formula" }>;

const KIND_LABEL: Record<string, string> = {
  learned: "learned", hyperparameter: "set by us", input: "input", computed: "computed", output: "output", constant: "constant",
};

export default function FormulaBlock({ b }: { b: FormulaB }) {
  const [open, setOpen] = useState(false);
  const [code, setCode] = useState(false);
  const [hl, setHl] = useState<string | null>(null);
  const bodyRef = useRef<HTMLDivElement>(null);
  const html = useMemo(() => tex(b.tex, true), [b.tex]);
  const vars = b.variables ?? [];

  useEffect(() => {
    const root = bodyRef.current;
    if (!root) return;
    root.querySelectorAll<HTMLElement>("[data-var]").forEach((el) => el.classList.toggle("hl", el.dataset.var === hl));
  }, [hl, html]);

  const onOver = (e: React.MouseEvent) => {
    const el = (e.target as HTMLElement).closest<HTMLElement>("[data-var]");
    setHl(el?.dataset.var ?? null);
    if (el && !open) setOpen(true);
  };

  return (
    <div className="block">
      <figure className="card vframe" style={{ margin: 0 }}>
        <div className="vframe-head">
          <div style={{ flex: 1 }}>
            <div className="vframe-kind">Formula</div>
            <div className="vframe-title">{b.title ?? "Formula"}</div>
          </div>
          <FrameButtons infoActive={open} onInfo={vars.length ? () => setOpen((o) => !o) : undefined}
            onCode={b.code?.length ? () => setCode(true) : undefined} />
        </div>
        <div className="formula-body" ref={bodyRef} onMouseOver={onOver} onMouseLeave={() => setHl(null)}
          dangerouslySetInnerHTML={{ __html: html }} />
        {b.md && <div style={{ padding: "0 20px 14px", color: "var(--text-2)", fontSize: ".93rem" }}><Markdown md={b.md} /></div>}
        <AnimatePresence initial={false}>
          {open && vars.length > 0 && (
            <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }} exit={{ height: 0, opacity: 0 }}
              transition={{ duration: .35, ease: [.22, .9, .3, 1] }} style={{ overflow: "hidden" }}>
              <div style={{ padding: "4px 20px 18px", overflowX: "auto" }}>
                <table className="var-table">
                  <thead><tr><th>Symbol</th><th>What it is</th><th>Type</th><th>Typical range</th></tr></thead>
                  <tbody>
                    {vars.map((v, i) => {
                      const id = v.id ?? `__${i}`;
                      return (
                        <tr key={i} className={hl === id ? "hl" : ""} onMouseEnter={() => setHl(id)} onMouseLeave={() => setHl(null)}>
                          <td dangerouslySetInnerHTML={{ __html: tex(v.symbol) }} />
                          <td><Markdown md={v.meaning + (v.notes ? `  \n<span style="color:var(--text-3)">${v.notes}</span>` : "")} /></td>
                          <td>{v.kind && <span className={`kind ${v.kind}`}>{KIND_LABEL[v.kind] ?? v.kind}</span>}</td>
                          <td style={{ whiteSpace: "nowrap" }}>{v.range ? <Markdown md={v.range} /> : "—"}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
        {!open && vars.length > 0 && (
          <div style={{ padding: "0 20px 14px", fontSize: ".8rem", color: "var(--text-3)" }}>
            Hover a symbol or press <b>ⓘ</b> to see what each variable means.
          </div>
        )}
        {code && <CodeViewer refs={b.code as CodeRef[]} title={b.title ?? "Formula"} onClose={() => setCode(false)} />}
      </figure>
      {b.visual && <div style={{ marginTop: 16 }}><VisualFrame spec={b.visual} kind="Try it" /></div>}
    </div>
  );
}
