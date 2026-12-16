"""Fail-closed guard: internal links/anchors in Markdown docs.

Every internal link target (inline, reference definition, HTML href)
must exist, and every ``#fragment`` must match a heading anchor
(GitHub slug rules, duplicates suffixed) or explicit ``<a name/id>``
in the target file. Backticked repo paths (``dir/file.ext``) must
also exist, except the pinned intentional references below:
historical/other-branch citations and the not-yet-created CI
workflow (Workflows permission pending; CI is not green, no final
GO is declared by this guard). A stale allowlist entry fails too,
so landing one of those files forces removing its exemption.
External URLs are out of scope (no network in tests).
"""
import collections
import pathlib
import re
import tempfile
import unittest
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Intentional dangling backticked paths -> why they do not exist here.
ALLOWED_DANGLING = {
    ".github/workflows/ci.yml":
        "blocked task T014; no .github/ until Workflows permission",
    ".github/workflows/tests.yml":
        "future CI destination in docs/ci/README.md, not yet created",
    "docs/activation-calibration.md":
        "cited as on branch v0.2 in the ideas inventory",
    "docs/audits/2026-12-04-hpsi-d15ac-r2-implementation-readiness-plan.md":
        "historical plan on origin/feat/hpsi-v0.2-p0-4-smollm2-t0",
    "docs/audits/2026-12-09-hpsi-d15be-g0-fixture-recovery-and-validation.md":
        "D-15BE record on feat/hpsi-v0.2-p0-4-smollm2-t0, not main",
    "sub/../k.json":
        "path-traversal example in a pregate evidence record",
    "tools/audit_hpsi_container.py":
        "historical code target, explicitly absent on this branch",
}

_LINK = re.compile(r'!?\[[^\]]*\]\(\s*(<[^>]+>|[^\s)]+)'
                   r'(?:\s+"[^"]*")?\s*\)')
_REFDEF = re.compile(r'^\s{0,3}\[[^\]]+\]:\s*(<[^>]+>|\S+)', re.M)
_HREF = re.compile(r'<a\s+[^>]*href=["\']([^"\']+)["\']')
_BACKTICK_PATH = re.compile(
    r'`([A-Za-z0-9_.\-/]+/[A-Za-z0-9_.\-/]+'
    r'\.(?:md|py|json|toml|c|yml|yaml|txt))`')
_SCHEME = re.compile(r'^[a-zA-Z][a-zA-Z0-9+.-]*:')


def _slug(heading):
    heading = re.sub(r'!?\[(.*?)\]\(.*?\)', r'\1', heading)
    heading = re.sub(r'<[^>]+>', '', heading).replace('`', '')
    return ''.join('-' if ch == ' ' else ch
                   for ch in heading.strip().lower()
                   if ch == ' ' or ch in '-_' or ch.isalnum())


def _anchors(text):
    seen, found, fenced = collections.Counter(), set(), False
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if re.match(r'^\s*(```|~~~)', line):
            fenced = not fenced
            continue
        if fenced:
            continue
        match = re.match(r'^#{1,6}\s+(.*?)\s*#*\s*$', line)
        if not match and line.strip() and i + 1 < len(lines) \
                and re.match(r'^(=+|-+)\s*$', lines[i + 1]):
            match = re.match(r'^(.*?)\s*$', line)  # setext heading
        if match:
            base = _slug(match.group(1))
            if base:
                n = seen[base]
                seen[base] += 1
                found.add(base if n == 0 else f'{base}-{n}')
        found.update(re.findall(
            r'<a\s+(?:name|id)=["\']([^"\']+)["\']', line))
    return found


def _without_fences(text):
    text = re.sub(r'```.*?```', '', text, flags=re.S)
    return re.sub(r'~~~.*?~~~', '', text, flags=re.S)


def _scan(root):
    """Return (broken, n_md, n_links, n_backtick_paths)."""
    md_files = sorted(p for p in root.rglob('*.md')
                      if '.git' not in p.parts)
    texts = {p: p.read_text(encoding='utf-8', errors='replace')
             for p in md_files}
    anchors = {p: _anchors(t) for p, t in texts.items()}
    broken, n_links, n_paths = [], 0, 0
    for path, text in texts.items():
        rel = path.relative_to(root)
        body = _without_fences(text)
        for ref in _BACKTICK_PATH.findall(body):
            if '...' in ref or ref.startswith('origin/'):
                continue
            n_paths += 1
            if ref in ALLOWED_DANGLING and root == ROOT:
                continue
            if not (root / ref).exists() \
                    and not (path.parent / ref).exists():
                broken.append(f'{rel}: dangling path `{ref}`')
        prose = re.sub(r'``[^`]*``|`[^`\n]*`', '', body, flags=re.S)
        targets = (_LINK.findall(prose) + _REFDEF.findall(prose)
                   + _HREF.findall(prose))
        for raw in targets:
            target = raw.strip('<>')
            if _SCHEME.match(target) or target.startswith('//'):
                continue
            n_links += 1
            dest, _, frag = target.partition('#')
            dest = urllib.parse.unquote(dest)
            frag = urllib.parse.unquote(frag)
            if not dest:
                if frag and frag not in anchors[path]:
                    broken.append(f'{rel}: missing anchor #{frag}')
                continue
            resolved = (root / dest.lstrip('/')) if dest.startswith('/') \
                else (path.parent / dest)
            if not resolved.exists():
                broken.append(f'{rel}: missing link target {target}')
            elif frag and resolved.suffix.lower() == '.md':
                key = next((p for p in md_files
                            if p.resolve() == resolved.resolve()), None)
                if key is None or frag not in anchors[key]:
                    broken.append(
                        f'{rel}: missing anchor {target}')
    return broken, len(md_files), n_links, n_paths


class TestDocsLinks(unittest.TestCase):
    def test_repo_internal_links_and_anchors_resolve(self):
        broken, n_md, n_links, n_paths = _scan(ROOT)
        # Fail closed if the walk/scan itself silently finds nothing.
        self.assertGreaterEqual(n_md, 100)
        self.assertGreaterEqual(n_links, 100)
        self.assertGreaterEqual(n_paths, 100)
        self.assertEqual(broken, [])

    def test_allowlist_not_stale(self):
        for ref in ALLOWED_DANGLING:
            self.assertFalse(
                (ROOT / ref).exists(),
                f'{ref} now exists; remove its ALLOWED_DANGLING entry')

    def test_guard_detects_broken_and_accepts_good(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / 'a.md').write_text(
                '# Title\n\n## Dup\n\n## Dup\n\n'
                '[ok](b.md#hello-world) [dup](#dup-1) '
                '[bad](nope.md) [bad-anchor](b.md#nope) '
                '[self-bad](#nope) `docs/missing.md`\n',
                encoding='utf-8')
            (root / 'b.md').write_text('# Hello, World!\n',
                                       encoding='utf-8')
            broken, *_ = _scan(root)
        self.assertEqual(len(broken), 4, broken)


if __name__ == '__main__':
    unittest.main()
