#!/usr/bin/env python3
"""Generate docs/specs-index.md: one line per specs/*/spec.md.

Consolidation aid for launch: nothing is deleted, moved, or archived;
the index only makes the 306 spec folders navigable and countable.
Regenerate with: python3 tools/specs_index.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def title(spec_md: Path) -> str:
    for line in spec_md.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return "(no title)"


def main() -> int:
    specs = sorted(p for p in (ROOT / "specs").iterdir() if p.is_dir())
    g0 = [p for p in specs if "-g0-" in p.name]
    lines = [
        "# Specs index (generated — do not edit by hand)",
        "",
        f"{len(specs)} spec folders under `specs/`, each with a `spec.md`;",
        f"{len(g0)} are `g0-*` micro-specs from the gate-evidence cycles.",
        "Nothing here is deleted, moved, or archived: marking specs as",
        "live/dead for launch is an owner decision (see",
        "`docs/launch-checklist.md`). G0 is approved within its stated scope only (no general GO); presence in",
        "this index is not evidence of passing anything.",
        "",
        "Regenerate: `python3 tools/specs_index.py`",
        "",
    ]
    for p in specs:
        lines.append(f"- [{p.name}](../specs/{p.name}/spec.md) — {title(p / 'spec.md')}")
    out = ROOT / "docs" / "specs-index.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{out}: {len(specs)} specs ({len(g0)} g0-*)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
