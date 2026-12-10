// Global state: theme, the journey (ordered pages), reading progress and the linear unlock rule.
//
// Rule: a page is open if it is the first page, if it was visited before, or if the page right before it has been
// read. The placement check can move the start line: every page in an earlier level is open (optional review) and
// the first page of the placed level is open. A page counts as "read" once the reader reaches its last step.
// Debug: typing the access code (DEBUG_CODE) opens every page without the placement check or reading order.
// Progress lives in localStorage, so it survives reloads; "Reset progress" in the menu clears it.
import { createContext, ReactNode, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { cachedGet, Journey, PageSummary, Site } from "./api";

const KEY = "hlj-progress-v1";
// Debug access code. Case and spaces are ignored, so "ece 525" and "ECE525" also work.
export const DEBUG_CODE = "ECE 525";
const norm = (c: string) => c.toUpperCase().replace(/\s+/g, "");
export type Level = "beginner" | "intermediate" | "advanced";
type Saved = { visited: string[]; read: string[]; placement?: Level | null; score?: number | null; fullAccess?: boolean };

function loadSaved(): Saved {
  try {
    const s = JSON.parse(localStorage.getItem(KEY) || "{}");
    return { visited: Array.isArray(s.visited) ? s.visited : [], read: Array.isArray(s.read) ? s.read : [],
      placement: s.placement ?? null, score: typeof s.score === "number" ? s.score : null, fullAccess: s.fullAccess === true };
  } catch { return { visited: [], read: [] }; }
}
function save(s: Saved) { try { localStorage.setItem(KEY, JSON.stringify(s)); } catch { /* private mode */ } }

type Ctx = {
  site: Site | null; journey: Journey | null; pages: PageSummary[]; loadError: string | null;
  visited: Set<string>; read: Set<string>;
  isUnlocked: (id: string) => boolean; markVisited: (id: string) => void; markRead: (id: string) => void;
  reset: () => void; placement: Level | null; score: number | null; setPlacement: (l: Level, score: number | null) => void;
  fullAccess: boolean; redeemCode: (code: string) => boolean;
  sectionOf: (id: string) => number; currentId: string | null; setCurrent: (id: string | null, frac?: number) => void;
  scrollFrac: number; progress: number; theme: string; toggleTheme: () => void; nextUnread: PageSummary | null;
};
const AppCtx = createContext<Ctx | null>(null);

export function AppProvider({ children }: { children: ReactNode }) {
  const [site, setSite] = useState<Site | null>(null);
  const [journey, setJourney] = useState<Journey | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [saved, setSaved] = useState<Saved>(loadSaved);
  const [currentId, setCurrentId] = useState<string | null>(null);
  const [scrollFrac, setScrollFrac] = useState(0);
  const [theme, setTheme] = useState(() => document.documentElement.dataset.theme || "light");

  useEffect(() => {
    Promise.all([cachedGet<Site>("/api/site"), cachedGet<Journey>("/api/journey")])
      .then(([s, j]) => { setSite(s); setJourney(j); })
      .catch((e) => setLoadError(String(e.message ?? e)));
  }, []);
  useEffect(() => save(saved), [saved]);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("hlj-theme", theme); } catch { /* ignore */ }
  }, [theme]);

  const pages = useMemo(() => journey?.sections.flatMap((s) => s.pages) ?? [], [journey]);
  const visited = useMemo(() => new Set(saved.visited), [saved.visited]);
  const read = useMemo(() => new Set(saved.read), [saved.read]);

  const sectionIds = useMemo(() => journey?.sections.map((s) => s.id) ?? [], [journey]);
  const sectionOf = useCallback((id: string) => {
    const p = pages.find((x) => x.id === id);
    return p ? sectionIds.indexOf(p.section) : -1;
  }, [pages, sectionIds]);
  const placedIdx = saved.placement ? Math.max(0, sectionIds.indexOf(saved.placement)) : 0;
  const isUnlocked = useCallback((id: string) => {
    const i = pages.findIndex((p) => p.id === id);
    if (i < 0) return false;
    if (saved.fullAccess) return true;
    if (i === 0 || visited.has(id) || read.has(pages[i - 1].id)) return true;
    const si = sectionIds.indexOf(pages[i].section);
    if (si < placedIdx) return true;
    return si === placedIdx && pages[i - 1].section !== pages[i].section;
  }, [pages, visited, read, sectionIds, placedIdx, saved.fullAccess]);

  const markVisited = useCallback((id: string) => setSaved((s) => s.visited.includes(id) ? s : { ...s, visited: [...s.visited, id] }), []);
  const markRead = useCallback((id: string) => setSaved((s) => s.read.includes(id) ? s : { ...s, read: [...s.read, id] }), []);
  const reset = useCallback(() => setSaved({ visited: [], read: [], placement: null, score: null }), []);
  const setPlacement = useCallback((l: Level, score: number | null) => setSaved((s) => ({ ...s, placement: l, score })), []);
  const redeemCode = useCallback((code: string) => {
    const ok = norm(code) === norm(DEBUG_CODE);
    if (ok) setSaved((s) => ({ ...s, fullAccess: true }));
    return ok;
  }, []);
  const setCurrent = useCallback((id: string | null, frac = 0) => { setCurrentId(id); setScrollFrac(frac); }, []);

  // Overall progress: every page has equal weight; the current unread page contributes its scroll fraction.
  const progress = useMemo(() => {
    if (!pages.length) return 0;
    // Levels below the placement count as done: the reader proved they know them.
    let done = pages.filter((p) => read.has(p.id) || sectionIds.indexOf(p.section) < placedIdx).length;
    if (currentId && !read.has(currentId)) done += Math.min(1, Math.max(0, scrollFrac));
    return done / pages.length;
  }, [pages, read, currentId, scrollFrac, sectionIds, placedIdx]);

  // Where to continue: the first unread page at or after the placed level.
  const nextUnread = useMemo(() => pages.find((p) => !read.has(p.id) && sectionIds.indexOf(p.section) >= placedIdx)
    ?? pages.find((p) => !read.has(p.id)) ?? null, [pages, read, sectionIds, placedIdx]);

  const value: Ctx = {
    site, journey, pages, loadError, visited, read, isUnlocked, markVisited, markRead, reset, currentId, setCurrent,
    placement: saved.placement ?? null, score: saved.score ?? null, setPlacement, sectionOf,
    fullAccess: saved.fullAccess === true, redeemCode,
    scrollFrac, progress, theme, toggleTheme: () => setTheme((t) => (t === "dark" ? "light" : "dark")), nextUnread,
  };
  return <AppCtx.Provider value={value}>{children}</AppCtx.Provider>;
}

export function useApp(): Ctx {
  const c = useContext(AppCtx);
  if (!c) throw new Error("useApp outside AppProvider");
  return c;
}

export const SECTION_COLOR: Record<string, string> = {
  beginner: "var(--beginner)", intermediate: "var(--intermediate)", advanced: "var(--advanced)",
};
