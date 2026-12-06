"""Validate every lesson page of the learning-journey website.

    python scripts/check_content.py          # list the journey + any problems; exit code 1 on errors

Checks content/**/*.yaml and src/models/plugins/<id>/lesson.yaml: required fields, unique ids, known
sections, visuals that exist in web/src/visuals/registry.ts, tour targets the visual really renders, and
"<->" code references that point at real files/symbols. See CONTENT_GUIDE.md for the rules.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server.content import load_content, load_site  # noqa: E402


def main() -> int:
    site = load_site()
    rep = load_content()
    print(f"Site: {site.get('title')}\n")
    n = 0
    for s in site["sections"]:
        pages = [p for p in rep.pages if p.section == s["id"]]
        print(f"{s['label']} ({len(pages)} pages)")
        for p in pages:
            n += 1
            origin = f"plug-in {p.model}" if p.model else p.source
            print(f"  {n:>2}. [{p.order:g}] {p.title:<45} id={p.id:<26} {p.group} · {origin}")
        print()
    for w in rep.warnings:
        print(f"WARNING {w['source']} [{w['page']}]: {w['error']}")
    for e in rep.errors:
        print(f"ERROR   {e['source']}" + (f" [{e['page']}]" if e["page"] else "") + f": {e['error']}")
    if rep.errors:
        print(f"\n{len(rep.errors)} error(s): those pages are NOT shown on the site until fixed.")
        return 1
    print(f"OK: {n} pages, {len(rep.warnings)} warning(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
