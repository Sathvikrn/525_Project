// Markdown with inline ($...$) and display ($$...$$) KaTeX math. Content comes from the repo's own lesson files.
import katex from "katex";
import { marked } from "marked";
import { useMemo } from "react";

export const KATEX_MACROS = {
  // \v{id}{tex} tags a variable so formula blocks can link it to the variable table.
  "\\v": "\\htmlData{var=#1}{#2}",
};

export function tex(src: string, display = false): string {
  try {
    return katex.renderToString(src, {
      displayMode: display, throwOnError: false, macros: { ...KATEX_MACROS }, strict: false,
      trust: (ctx: { command: string }) => ctx.command === "\\htmlData",
    });
  } catch {
    return src;
  }
}

export function renderMarkdown(md: string): string {
  const math: string[] = [];
  const stash = (html: string) => `\u0000${math.push(html) - 1}\u0000`;
  const withMath = md
    .replace(/\$\$([\s\S]+?)\$\$/g, (_, m) => stash(tex(m, true)))
    .replace(/(^|[^\\$])\$([^$\n]+?)\$/g, (_, pre, m) => pre + stash(tex(m, false)));
  const html = marked.parse(withMath, { async: false, gfm: true, breaks: false }) as string;
  return html.replace(/\u0000(\d+)\u0000/g, (_, i) => math[Number(i)]);
}

export default function Markdown({ md, className = "" }: { md?: unknown; className?: string }) {
  // Defensive: lesson YAML is validated server-side, but never let one malformed field crash a page.
  const html = useMemo(() => renderMarkdown(md == null ? "" : typeof md === "string" ? md : String(md)), [md]);
  if (!md) return null;
  return <div className={`md ${className}`} dangerouslySetInnerHTML={{ __html: html }} />;
}
