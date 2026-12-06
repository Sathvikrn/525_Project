// The "<->" popup, split in two: the LIVE source on the left (fetched from /api/source, so it is always the code
// in the repository) and a plain-language walkthrough on the right. Hover a step to light up its lines; hover a
// line to find its step. The "Key details" box holds the facts worth remembering (shapes, defaults, formulas).
import { AnimatePresence, motion } from "framer-motion";
import hljs from "highlight.js/lib/core";
import python from "highlight.js/lib/languages/python";
import typescript from "highlight.js/lib/languages/typescript";
import yaml from "highlight.js/lib/languages/yaml";
import { useEffect, useMemo, useRef, useState } from "react";
import { CodeRef, SourceResult, cachedGet } from "../api";
import { CloseIcon, CopyIcon } from "./Icons";

hljs.registerLanguage("python", python);
hljs.registerLanguage("typescript", typescript);
hljs.registerLanguage("yaml", yaml);

function escape(s: string) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }

// Split highlighted HTML into lines while keeping open <span>s balanced across line breaks.
function splitHtmlLines(html: string): string[] {
  const out: string[] = [];
  const open: string[] = [];
  for (const raw of html.split("\n")) {
    let line = open.join("") + raw;
    const tags = raw.match(/<span[^>]*>|<\/span>/g) ?? [];
    for (const t of tags) { if (t.startsWith("</")) open.pop(); else open.push(t); }
    line += "</span>".repeat(open.length);
    out.push(line);
  }
  return out;
}

// Inline `code` in the notes.
function Rich({ text }: { text: string }) {
  const parts = text.split(/(`[^`]+`)/g);
  return <>{parts.map((p, i) => (p.startsWith("`") ? <code key={i}>{p.slice(1, -1)}</code> : <span key={i}>{p}</span>))}</>;
}

function SplitView({ src }: { src: SourceResult }) {
  const ex = src.explain ?? { summary: "", key: [], notes: [], curated: false };
  const [active, setActive] = useState<number | null>(null);
  const [pinned, setPinned] = useState<number | null>(null);
  const codeRef = useRef<HTMLDivElement>(null);
  const cur = pinned ?? active;
  const lines = useMemo(() => {
    const lang = hljs.getLanguage(src.language) ? src.language : "plaintext";
    const html = lang === "plaintext" ? escape(src.code) : hljs.highlight(src.code, { language: lang }).value;
    return splitHtmlLines(html);
  }, [src]);
  const noteAt = (ln: number) => ex.notes.findIndex((n) => ln >= n.start && ln <= n.end);
  const startOf = new Map(ex.notes.map((n, i) => [n.start, i]));
  const focus = (i: number) => {
    setActive(i);
    const el = codeRef.current?.querySelector(`[data-ln="${ex.notes[i].start}"]`);
    el?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  };

  return (
    <div className="code-split">
      <div className="code-body" ref={codeRef} onMouseLeave={() => setActive(null)}>
        <pre><code>
          {lines.map((l, i) => {
            const ln = src.start_line + i;
            const ni = noteAt(ln);
            const on = cur != null && ni === cur;
            const marker = startOf.get(ln);
            return (
              <div className={`code-line ${on ? "hl" : ""} ${cur != null && !on ? "dim" : ""}`} key={i} data-ln={ln}
                onMouseEnter={() => ni >= 0 && setActive(ni)} onClick={() => ni >= 0 && setPinned(pinned === ni ? null : ni)}>
                <span className="ln">{marker != null ? <b className="step-dot">{marker + 1}</b> : ln}</span>
                <span className="lc" dangerouslySetInnerHTML={{ __html: l || " " }} />
              </div>
            );
          })}
        </code></pre>
      </div>
      <aside className="code-explain">
        {ex.summary && <p className="code-summary">{ex.summary}</p>}
        {ex.key.length > 0 && (
          <div className="key-box">
            <div className="key-title">🔑 Key details</div>
            <ul>{ex.key.map((k, i) => <li key={i}><Rich text={k} /></li>)}</ul>
          </div>
        )}
        {ex.notes.length > 0 ? (
          <>
            <div className="steps-title">Walkthrough <span>hover a step · click to pin</span></div>
            <ol className="code-steps">
              {ex.notes.map((n, i) => (
                <li key={i} className={`${cur === i ? "on" : ""} ${pinned === i ? "pinned" : ""}`}
                  onMouseEnter={() => focus(i)} onMouseLeave={() => setActive(null)} onClick={() => setPinned(pinned === i ? null : i)}>
                  <span className="step-n">{i + 1}</span>
                  <div>
                    <span className="step-lines">line{n.end > n.start ? `s ${n.start}–${n.end}` : ` ${n.start}`}</span>
                    <Rich text={n.text} />
                  </div>
                </li>
              ))}
            </ol>
          </>
        ) : (
          <p className="muted small-note">{ex.summary || ex.key.length ? "This snippet is short enough to read straight through." : "No walkthrough for this snippet yet. Hover the code to explore, or add an entry to content/_code_notes.yaml."}</p>
        )}
      </aside>
    </div>
  );
}

export default function CodeViewer({ refs, title, onClose }: { refs: CodeRef[]; title: string; onClose: () => void }) {
  const [tab, setTab] = useState(0);
  const [src, setSrc] = useState<SourceResult | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const ref = refs[tab];

  useEffect(() => {
    if (!ref) return;
    setSrc(null); setErr(null);
    const q = `/api/source?path=${encodeURIComponent(ref.path)}${ref.symbol ? `&symbol=${encodeURIComponent(ref.symbol)}` : ""}`;
    cachedGet<SourceResult>(q).then(setSrc, (e) => setErr(String(e.message ?? e)));
  }, [ref]);
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);

  return (
    <AnimatePresence>
      <motion.div className="modal-backdrop" onClick={onClose} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
        <motion.div className="modal card split" onClick={(e) => e.stopPropagation()} initial={{ y: 24, opacity: 0, scale: .98 }}
          animate={{ y: 0, opacity: 1, scale: 1 }} transition={{ type: "spring", stiffness: 300, damping: 28 }}
          role="dialog" aria-label={`Code for ${title}`}>
          <div className="modal-head">
            <span className="vframe-kind" style={{ fontFamily: "var(--mono)" }}>&lt;-&gt;</span>
            <h4>How this is built · {title}</h4>
            <button className="icon-btn small" onClick={onClose} aria-label="Close"><CloseIcon size={16} /></button>
          </div>
          {refs.length > 1 && (
            <div className="code-tabs">
              {refs.map((r, i) => (
                <button key={i} className={i === tab ? "on" : ""} onClick={() => setTab(i)}>{r.label ?? r.symbol ?? r.path.split("/").pop()}</button>
              ))}
            </div>
          )}
          <div className="code-meta">
            <span>{ref?.path}{src ? `:${src.start_line}-${src.end_line}` : ""}</span>
            {ref?.symbol && <span>· {ref.symbol}</span>}
            <span style={{ flex: 1 }} />
            {src?.url && <a href={src.url} target="_blank" rel="noreferrer">Open on GitHub</a>}
            {src && (
              <button className="btn ghost sm" onClick={() => { navigator.clipboard?.writeText(src.code); setCopied(true); setTimeout(() => setCopied(false), 1200); }}>
                <CopyIcon size={13} /> {copied ? "Copied" : "Copy"}
              </button>
            )}
          </div>
          {err && <div className="empty">Could not load source: {err}</div>}
          {!err && !src && <div className="empty">Loading…</div>}
          {src && <SplitView key={`${src.path}:${src.symbol}`} src={src} />}
        </motion.div>
      </motion.div>
    </AnimatePresence>
  );
}
