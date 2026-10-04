#!/usr/bin/env python3
"""Validate (and optionally repair) relative links in the documentation trees.

Usage:
    python scripts/check_doc_links.py [--fix] [--include-legacy] [PATH ...]
    python scripts/check_doc_links.py --self-test

Default targets: README.md README.zh-CN.md docs/en docs/zh.
--fix rewrites every resolvable-but-wrong link to its canonical target,
preferring the in-tree copy, then the legacy docs/ location, then the
repository root. Exit code: 0 = all links resolve, 1 = unresolved or
non-canonical links remain.
"""
from __future__ import annotations

import argparse
import os
import re
import tempfile
import urllib.parse
from pathlib import Path

SKIP_URL = re.compile(r"^(?:[a-z][a-z0-9+.-]*:|#)", re.I)
# Labeled form [t](url) contains ](url), so one pattern also sees badge
# outer targets: [![alt](img)](target) scans both img and target.
LINK = re.compile(r"\]\(([^)\s]+)")
# CommonMark fence: at most 3 spaces of indent. 4+ spaces is indented code,
# not a fence — treating it as an opener would swallow later real links.
FENCE = re.compile(r"^(?: {0,3})(`{3,}|~{3,})")
BACKTICK_RUN = re.compile(r"`+")


def tree_of(path: Path) -> str | None:
    p = path.as_posix()
    if p == "README.md":
        return "en"
    if p == "README.zh-CN.md":
        return "zh"
    if p.startswith("docs/en/"):
        return "en"
    if p.startswith("docs/zh/"):
        return "zh"
    return None


def candidates(clean: str, file: Path, tree: str | None, root: Path) -> list[Path]:
    """Ordered on-disk candidate targets for relative link `clean` (no anchor)."""
    parts = [seg for seg in Path(clean).parts if seg != ".."]
    stripped = Path(*parts) if parts else Path()
    # In-tree lookup is path-relative-to-docs/: drop a leading docs/ so
    # README-style docs/X.md finds docs/{tree}/X.md. Do NOT also strip en|zh
    # — that would rewrite deliberate cross-language docs/zh/X.md links.
    tree_parts = list(parts)
    if tree_parts and tree_parts[0] == "docs":
        tree_parts = tree_parts[1:]
    tree_rel = Path(*tree_parts) if tree_parts else Path()
    out: list[Path] = []
    if tree:
        out.append((root / "docs" / tree / tree_rel).resolve())
    out.append((file.parent / clean).resolve())
    out.append((root / "docs" / stripped).resolve())
    out.append((root / stripped).resolve())
    # de-duplicate, keep order
    seen, uniq = set(), []
    for p in out:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def rel_link(target: Path, file: Path) -> str:
    return Path(os.path.relpath(target, start=file.parent)).as_posix()


def in_inline_code(line: str, pos: int) -> bool:
    """True if pos sits between a matched pair of equal-length backtick runs.

    Pairing by run length handles ``...`` (which an odd/even backtick count
    misreads as closed before the content ends).
    """
    runs = list(BACKTICK_RUN.finditer(line))
    i = 0
    while i < len(runs):
        n = len(runs[i].group(0))
        j = i + 1
        while j < len(runs) and len(runs[j].group(0)) != n:
            j += 1
        if j >= len(runs):
            break  # unclosed opener is not a code span
        open_end = runs[i].end()
        close_start = runs[j].start()
        if open_end <= pos < close_start:
            return True
        i = j + 1
    return False


def check_file(file: Path, root: Path, fix: bool):
    """-> (broken: list[str], fixed: list[str])"""
    broken, fixed = [], []
    # newline="" keeps the file's original line endings on write (F9).
    with file.open("r", encoding="utf-8", newline="") as fh:
        text = fh.read()
    lines = text.splitlines(keepends=True)
    try:
        tree = tree_of(file.relative_to(root))
    except ValueError:
        tree = None
    seen: set[str] = set()
    fence_marker: str | None = None
    out_lines: list[str] = []
    changed = False
    for lineno, line in enumerate(lines, 1):
        fence_m = FENCE.match(line)
        if fence_m:
            run = fence_m.group(1)
            if fence_marker is None:
                fence_marker = run
            elif run[0] == fence_marker[0] and len(run) >= len(fence_marker):
                fence_marker = None
            out_lines.append(line)
            continue
        if fence_marker is not None:
            out_lines.append(line)
            continue
        # Span-based rewrite (F2): replace only each url group, one pass.
        repls: list[tuple[int, int, str, str]] = []
        for m in LINK.finditer(line):
            url = m.group(1)
            start, end = m.span(1)
            if in_inline_code(line, start):
                continue
            if SKIP_URL.match(url):
                continue
            clean, sep, anchor = url.partition("#")
            if not clean:
                continue  # pure anchor
            resolved_clean = urllib.parse.unquote(clean)
            rel = candidates(resolved_clean, file, tree, root)
            existing = next((p for p in rel if p.exists()), None)
            if existing is None:
                msg = f"{file}:{lineno}: broken link ({url})"
                if msg not in seen:
                    seen.add(msg)
                    broken.append(msg)
                continue
            # Percent-encode so the encoded form IS canonical: a written
            # spaced%20name.md compares equal and is left alone; never emit a
            # raw space (the link token is [^)\s]+ and would re-parse broken).
            want_path = urllib.parse.quote(rel_link(existing, file), safe="/")
            # Directory links keep a written trailing slash (F7).
            if clean.endswith("/") and existing.is_dir():
                want_path += "/"
            want = want_path + (sep + anchor if sep else "")
            if want != url:
                if fix:
                    repls.append((start, end, url, want))
                else:
                    msg = f"{file}:{lineno}: wrong link ({url}, should be {want})"
                    if msg not in seen:
                        seen.add(msg)
                        broken.append(msg)
        if repls:
            new_line = line
            applied: list[tuple[str, str]] = []
            for start, end, old_url, new_url in sorted(repls, key=lambda r: -r[0]):
                new_line = new_line[:start] + new_url + new_line[end:]
                applied.append((old_url, new_url))
            if new_line != line:
                changed = True
                for old_url, new_url in applied:
                    msg = f"{file}:{lineno}: {old_url} -> {new_url}"
                    if msg not in seen:
                        seen.add(msg)
                        fixed.append(msg)
            out_lines.append(new_line)
        else:
            out_lines.append(line)
    if fix and changed:
        with file.open("w", encoding="utf-8", newline="") as fh:
            fh.write("".join(out_lines))
    return broken, fixed


def collect(targets: list[str], root: Path, include_legacy: bool) -> tuple[list[Path], list[Path]]:
    """-> (default_files, legacy_files) — legacy is report-only when --fix."""
    files = []
    for t in targets:
        p = root / t
        if p.is_file() and p.suffix == ".md":
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*.md")))
    legacy = []
    if include_legacy:
        legacy.extend(sorted((root / "docs").glob("*.md")))
        legacy.extend(sorted((root / "docs" / "examples").glob("*.md")))
    # unique, stable
    def uniq(seq: list[Path]) -> list[Path]:
        seen, out = set(), []
        for f in seq:
            r = f.resolve()
            if r not in seen:
                seen.add(r)
                out.append(f)
        return out

    return uniq(files), uniq(legacy)


def run_self_tests() -> int:
    failures = 0

    def check(name, cond, detail=""):
        nonlocal failures
        if cond:
            print(f"PASS  {name}")
        else:
            failures += 1
            print(f"FAIL  {name}: {detail}")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "docs" / "en").mkdir(parents=True)
        (root / "docs" / "zh").mkdir(parents=True)
        (root / "docs" / "images").mkdir(parents=True)
        (root / "docs" / "en" / "B.md").write_text("# B\n", encoding="utf-8")
        (root / "docs" / "X.md").write_text("# legacy X\n", encoding="utf-8")
        (root / "docs" / "images" / "i.png").write_bytes(b"x")

        # 1) link to un-migrated sibling falls back to legacy docs/
        f1 = root / "docs" / "en" / "A.md"
        f1.write_text("[X](X.md)\n", encoding="utf-8")
        broken, fixed = check_file(f1, root, fix=True)
        check("legacy fallback fixed", "[X](../X.md)" in f1.read_text(encoding="utf-8"),
              f1.read_text(encoding="utf-8"))

        # 2) in-tree preferred over legacy
        f2 = root / "docs" / "en" / "C.md"
        f2.write_text("[B](../B.md)\n", encoding="utf-8")
        check_file(f2, root, fix=True)
        check("in-tree preferred", "[B](B.md)" in f2.read_text(encoding="utf-8"),
              f2.read_text(encoding="utf-8"))

        # 3) image path resolves to shared docs/images
        f3 = root / "docs" / "en" / "D.md"
        f3.write_text("![i](images/i.png)\n", encoding="utf-8")
        check_file(f3, root, fix=True)
        check("shared image fixed", "](../images/i.png)" in f3.read_text(encoding="utf-8"),
              f3.read_text(encoding="utf-8"))

        # 4) genuinely broken link reported
        f4 = root / "docs" / "en" / "E.md"
        f4.write_text("[nope](nowhere.md)\n", encoding="utf-8")
        broken, _ = check_file(f4, root, fix=False)
        check("broken reported", len(broken) == 1, broken)

        # 5) README migrated-target preference
        (root / "docs" / "en" / "HPC-Performance.md").write_text("# h\n", encoding="utf-8")
        r = root / "README.md"
        r.write_text("[g](docs/HPC-Performance.md)\n", encoding="utf-8")
        check_file(r, root, fix=True)
        check("readme flips to en tree", "](docs/en/HPC-Performance.md)" in r.read_text(encoding="utf-8"),
              r.read_text(encoding="utf-8"))

        # 6) http and pure-anchor links skipped
        f6 = root / "docs" / "en" / "F.md"
        f6.write_text("[a](https://example.com) [b](#anchor)\n", encoding="utf-8")
        broken, fixed = check_file(f6, root, fix=False)
        check("external skipped", not broken and not fixed, broken)

        # 7) cross-language link preserved (docs/zh must not flip to docs/en)
        (root / "docs" / "zh" / "X.md").write_text("# zh X\n", encoding="utf-8")
        r7 = root / "README.md"
        r7.write_text("[z](docs/zh/X.md)\n", encoding="utf-8")
        check_file(r7, root, fix=True)
        check("cross-lang preserved", "](docs/zh/X.md)" in r7.read_text(encoding="utf-8"),
              r7.read_text(encoding="utf-8"))

        # 8) fenced code blocks are neither reported nor rewritten
        f8 = root / "docs" / "en" / "G.md"
        f8.write_text("```markdown\n[dead](nowhere.md)\n[B](../B.md)\n```\n", encoding="utf-8")
        broken8, _ = check_file(f8, root, fix=False)
        check_file(f8, root, fix=True)
        check("fence skipped",
              not broken8 and "[B](../B.md)" in f8.read_text(encoding="utf-8"),
              f"{broken8} {f8.read_text(encoding='utf-8')!r}")

        # 9) badge outer target scanned (inner image is already canonical here)
        f9 = root / "docs" / "H.md"
        f9.write_text("[![i](images/i.png)](nowhere.md)\n", encoding="utf-8")
        broken9, _ = check_file(f9, root, fix=False)
        check("badge outer scanned",
              len(broken9) == 1 and "nowhere.md" in broken9[0],
              broken9)

        # 10) title syntax keeps the title when the url span is rewritten
        (root / "docs" / "legacy.md").write_text("# legacy\n", encoding="utf-8")
        f10 = root / "docs" / "en" / "I.md"
        f10.write_text("[t](legacy.md \"Legacy\")\n", encoding="utf-8")
        check_file(f10, root, fix=True)
        check("title syntax", "](../legacy.md \"Legacy\")" in f10.read_text(encoding="utf-8"),
              f10.read_text(encoding="utf-8"))

        # 11) trailing-slash directory link kept; --fix is idempotent
        (root / "docs" / "en" / "subdir").mkdir()
        f11 = root / "docs" / "en" / "J.md"
        f11.write_text("[s](subdir/)\n", encoding="utf-8")
        broken11, _ = check_file(f11, root, fix=False)
        check_file(f11, root, fix=True)
        content11 = f11.read_text(encoding="utf-8")
        _, fixed11b = check_file(f11, root, fix=True)
        check("trailing slash",
              not broken11 and "](subdir/)" in content11 and not fixed11b,
              f"{broken11} {content11!r} {fixed11b}")

        # 12) --include-legacy never mutates legacy docs, still fixes defaults
        legacy = root / "docs" / "L.md"
        legacy.write_text("[x](./L2.md)\n", encoding="utf-8")
        (root / "docs" / "L2.md").write_text("# L2\n", encoding="utf-8")
        readme_zh = root / "README.zh-CN.md"
        readme_zh.write_text("[y](./docs/L2.md)\n", encoding="utf-8")
        old_cwd = os.getcwd()
        try:
            os.chdir(root)
            main(["--include-legacy", "--fix"])
        finally:
            os.chdir(old_cwd)
        check("legacy never mutated",
              legacy.read_text(encoding="utf-8") == "[x](./L2.md)\n"
              and "](docs/L2.md)" in readme_zh.read_text(encoding="utf-8"),
              f"legacy={legacy.read_text(encoding='utf-8')!r} "
              f"readme={readme_zh.read_text(encoding='utf-8')!r}")

        # 13) percent-encoded url is canonical; never rewrite to a raw space
        (root / "docs" / "en" / "spaced name.md").write_text("# spaced\n", encoding="utf-8")
        f13 = root / "docs" / "en" / "K.md"
        f13.write_text("[s](spaced%20name.md)\n", encoding="utf-8")
        broken13, fixed13 = check_file(f13, root, fix=False)
        check_file(f13, root, fix=True)
        content13 = f13.read_text(encoding="utf-8")
        f13b = root / "docs" / "en" / "K2.md"
        f13b.write_text("[s](./spaced%20name.md)\n", encoding="utf-8")
        check_file(f13b, root, fix=True)
        content13b = f13b.read_text(encoding="utf-8")
        check("pct20 canonical",
              not broken13 and not fixed13 and content13 == "[s](spaced%20name.md)\n"
              and "](spaced%20name.md)" in content13b
              and "spaced name.md" not in content13b,
              f"{broken13} {fixed13} {content13!r} {content13b!r}")

    print("self-test failures:", failures)
    return 1 if failures else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*", help="files/dirs to scan (default: README.md README.zh-CN.md docs/en docs/zh)")
    ap.add_argument("--fix", action="store_true", help="rewrite resolvable links")
    ap.add_argument("--include-legacy", action="store_true", help="also scan legacy docs/*.md and docs/examples/*.md (report-only)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_tests()
    root = Path.cwd()
    targets = args.paths or ["README.md", "README.zh-CN.md", "docs/en", "docs/zh"]
    for t in args.paths:
        if not (root / t).exists():
            print(f"WARN no such path: {t}")
    default_files, legacy_files = collect(targets, root, args.include_legacy)
    default_set = {f.resolve() for f in default_files}
    files = [f for f in default_files if f.exists()]
    # --include-legacy is report-only: those files never get fix=True (F6).
    for f in legacy_files:
        if f.exists() and f.resolve() not in default_set:
            files.append(f)
    if not files:
        print("no markdown files matched (run after the target files exist)")
        return 0
    broken, fixed = [], []
    for f in files:
        can_fix = args.fix and f.resolve() in default_set
        b, x = check_file(f, root, can_fix)
        broken.extend(b)
        fixed.extend(x)
    for line in fixed:
        print("FIXED " + line)
    for line in broken:
        print("BROKEN " + line)
    print(f"scanned {len(files)} file(s): {len(fixed)} fixed, {len(broken)} unresolved")
    return 1 if broken else 0


if __name__ == "__main__":
    raise SystemExit(main())
