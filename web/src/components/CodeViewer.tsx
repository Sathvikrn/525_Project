// The "<->" modal: shows the LIVE source of the referenced files/symbols (fetched from /api/source), so the code
// on screen is always the code in the repository. One tab per reference, plus the visual's own component.
import { AnimatePresence, motion } from "framer-motion";
import hljs from "highlight.js/lib/core";
import python from "highlight.js/lib/languages/python";
import typescript from "highlight.js/lib/languages/typescript";
import yaml from "highlight.js/lib/languages/yaml";
import { useEffect, useMemo, useState } from "react";
import { CodeRef, SourceResult, cachedGet } from "../api";
import { CloseIcon, CopyIcon } from "./Icons";

hljs.registerLanguage("python", python);
hljs.registerLanguage("typescript", typescript);
hljs.registerLanguage("yaml", yaml);

function Highlighted({ src }: { src: SourceResult }) {
  const lines = useMemo(() => {
    const lang = hljs.getLanguage(src.language) ? src.language : "plaintext";
    const html = lang === "plaintext" ? escape(src.code) : hljs.highlight(src.code, { language: lang }).value;
    return splitHtmlLines(html);
  }, [src]);
  return (
    <pre><code>
      {lines.map((l, i) => (
        <div className="code-line" key={i}>
          <span className="ln">{src.start_line + i}</span>
          <span className="lc" dangerouslySetInnerHTML={{ __html: l || " " }} />
        </div>
      ))}
    </code></pre>
  );
}

function escape(s: string) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }

// Split highlighted HTML into lines while keeping open <span>s balanced across line breaks.
function splitHtmlLines(html: string): string[] {
  const out: string[] = [];
  let open: string[] = [];
  for (const raw of html.split("\n")) {
    let line = open.join("") + raw;
    const tags = raw.match(/<span[^>]*>|<\/span>/g) ?? [];
    for (const t of tags) { if (t.startsWith("</")) open.pop(); else open.push(t); }
    line += "</span>".repeat(open.length);
    out.push(line);
  }
  return out;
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
        <motion.div className="modal card" onClick={(e) => e.stopPropagation()} initial={{ y: 24, opacity: 0, scale: .98 }}
          animate={{ y: 0, opacity: 1, scale: 1 }} transition={{ type: "spring", stiffness: 300, damping: 28 }}
          role="dialog" aria-label={`Code for ${title}`}>
          <div className="modal-head">
            <span className="vframe-kind" style={{ fontFamily: "var(--mono)" }}>&lt;-&gt;</span>
            <h4>How this is implemented · {title}</h4>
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
          <div className="code-body">
            {err && <div className="empty">Could not load source: {err}</div>}
            {!err && !src && <div className="empty">Loading…</div>}
            {src && <Highlighted src={src} />}
          </div>
        </motion.div>
      </motion.div>
    </AnimatePresence>
  );
}
