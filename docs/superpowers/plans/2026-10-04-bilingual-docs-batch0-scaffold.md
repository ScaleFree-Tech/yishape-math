# Bilingual Docs Split — Batch 0 (Scaffold) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Land the batch-0 scaffolding for the bilingual documentation split: split tooling, link checker, doc-example compile harness, split root README (`README.md` EN + `README.zh-CN.md`), and the new `docs/en/` + `docs/zh/` indexes.

**Architecture:** A deterministic Python script splits paragraph-level bilingual Markdown into two single-language trees, emitting `TODO-i18n` markers for blocks that need translation; a second Python script validates/repairs relative links with migration-aware candidate resolution; a JUnit harness extracts ` ```java ` complete examples from the doc trees and compiles them with the JDK compiler. Spec: `docs/superpowers/specs/2026-10-04-bilingual-docs-split-design.md` (batches 1–8 get their own plans later).

**Tech Stack:** Python 3.12 (stdlib only), Java 25 / JUnit 5 / `javax.tools`, Maven.

**Scope:** Batch 0 only. Topic docs under `docs/*.md` remain untouched in place until their batches.

---

## File Structure

| File | Responsibility |
|------|----------------|
| `scripts/split_bilingual_docs.py` (create) | Split one bilingual markdown file → `(en, zh, report)`; `--self-test` |
| `scripts/check_doc_links.py` (create) | Validate/fix relative links in README.md, README.zh-CN.md, docs/en, docs/zh; `--self-test` |
| `src/test/java/com/yishape/lab/docs/DocSnippetExtractor.java` (create) | Extract complete examples from markdown, assign unique class names |
| `src/test/java/com/yishape/lab/docs/DocSnippetCompiler.java` (create) | Compile extracted snippets via `javax.tools`, map errors to sources |
| `src/test/java/com/yishape/lab/docs/DocSnippetExtractorTest.java` (create) | TDD tests for extractor |
| `src/test/java/com/yishape/lab/docs/DocSnippetCompilerTest.java` (create) | TDD tests for compiler |
| `src/test/java/com/yishape/lab/docs/DocExampleCompileTest.java` (create) | Integration: compile every complete example in `docs/en` + `docs/zh` |
| `README.md` (modify) | Becomes pure English, template switcher, stale fixes |
| `README.zh-CN.md` (create) | Chinese README |
| `docs/en/README.md`, `docs/zh/README.md` (create) | New documentation indexes |
| `docs/README.md` (delete, `git rm`) | Replaced by the two new indexes |

---

### Task 0: Spec amendments (two design refinements discovered while planning)

**Files:**
- Modify: `docs/superpowers/specs/2026-10-04-bilingual-docs-split-design.md`

- [ ] **Step 1: Apply amendment 1 — code-comment splitting is a script job**

In the Section 3 routing table, replace the row:

```markdown
| 代码块 | 不判语言 | 两棵树各放一份；注释翻译在质量修订阶段做 |
```

with:

```markdown
| 代码块 | 不判语言 | 两棵树各放一份；`// 中文 / English` 形式的行内注释由脚本按行拆分；单语言注释在目标树以 `TODO-i18n` 标记，翻译在质量修订阶段做 |
```

- [ ] **Step 2: Apply amendment 2 — unique class names instead of dedupe**

In Section 5, replace item 3:

```markdown
3. **防重复**：`en/` 与 `zh/` 同名文件的完整示例去重后编译（注释不同但类名相同 → 类名加哈希后缀避免冲突）。
```

with:

```markdown
3. **类名唯一化**：每个完整示例的类名替换为 `DocSnip<hash>`（由来源文件与块序号派生），`en/` 与 `zh/` 两份示例各自编译，天然避免类名冲突，无需去重。
```

- [ ] **Step 3: Commit**

```bash
git add docs/superpowers/specs/2026-10-04-bilingual-docs-split-design.md
git commit -m "docs: amend bilingual spec (comment split, unique snippet class names)

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 1: Split script `scripts/split_bilingual_docs.py`

**Files:**
- Create: `scripts/split_bilingual_docs.py`

- [ ] **Step 1: Write the self-test section first (fails: functions not implemented)**

Create the file with exactly this content (header + self-tests; implementation comes in Step 3):

```python
#!/usr/bin/env python3
"""Split a paragraph-level bilingual Markdown file into English and Chinese versions.

Usage:
    python scripts/split_bilingual_docs.py INPUT.md --en-out EN.md --zh-out ZH.md
    python scripts/split_bilingual_docs.py --self-test

Deterministic: same input -> same outputs (outputs are overwritten). Blocks that
exist in only one language are copied into the other tree prefixed with a
`TODO-i18n` marker; the quality pass replaces each marker with a translation.
A report listing every marker is written to
target/doc-split-report/<en-out-name>.report.md (override with --report).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HAN = re.compile(r"[一-鿿-鿿㐀-䶿]")
TODO = "TODO-i18n"
FENCE_OPEN = re.compile(r"^\s*(?:```|~~~)")
FENCE_CLOSE = re.compile(r"^\s*(?:```|~~~)\s*$")
HEADING_RE = re.compile(r"^(#{1,6})(\s+)(.+)$")
LIST_ITEM_RE = re.compile(r"^(\s*(?:[-*+]|\d+[.)])\s+)(.*)$")
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)")


def run_self_tests() -> int:
    """Return 0 when every case passes, 1 otherwise. Cases define the public
    contract of split_document(); implementation lives below."""
    cases = []

    def case(name):
        def deco(fn):
            cases.append((name, fn))
            return fn
        return deco

    @case("bilingual heading splits into two titles")
    def _():
        en, zh, _rep = split_document("## 概述 / Overview\n\nzh para.\n\nEnglish para here.\n")
        assert "## Overview" in en and "概述" not in en, en
        assert "## 概述" in zh and "Overview" not in zh, zh

    @case("zh+en paragraph pair routes without markers")
    def _():
        en, zh, rep = split_document("这是中文介绍段落，描述功能与用法。\n\nThis is the English intro paragraph describing features and usage.\n")
        assert "English intro" in en and "中文介绍" not in en, en
        assert "中文介绍" in zh and "English intro" not in zh, zh
        assert "TODO-i18n" not in en and "TODO-i18n" not in zh, (en, zh)

    @case("unpaired zh paragraph gets TODO marker in en")
    def _():
        en, zh, rep = split_document("仅有中文的段落没有任何英文对应内容。\n")
        assert TODO in en and "仅有中文" in en, en
        assert "仅有中文" in zh and TODO not in zh, zh
        assert "translate to en" in rep, rep

    @case("unpaired en paragraph gets TODO marker in zh")
    def _():
        en, zh, rep = split_document("An English-only paragraph with no Chinese twin anywhere nearby.\n")
        assert "English-only" in en and TODO not in en, en
        assert TODO in zh and "English-only" in zh, zh
        assert "translate to zh" in rep, rep

    @case("single-line bilingual para splits on slash")
    def _():
        en, zh, _ = split_document("支持L1、L2正则化 / Supports L1, L2 regularization\n")
        assert zh.strip() == "支持L1、L2正则化", zh
        assert en.strip() == "Supports L1, L2 regularization", en

    @case("bilingual code comment splits per tree")
    def _():
        md = "```java\n// 创建向量（推荐用 Linalg）/ Create vectors (recommended via Linalg)\nint x = 1;\n```\n"
        en, zh, _ = split_document(md)
        assert "// Create vectors" in en and "创建向量" not in en, en
        assert "// 创建向量" in zh and "Create vectors" not in zh, zh
        assert en.count("```") == zh.count("```")

    @case("Han-only code comment marked in en, kept in zh")
    def _():
        md = "```java\n// 归一化返回新向量\nint x = 1;\n```\n"
        en, zh, rep = split_document(md)
        assert TODO in en and "归一化" in en, en
        assert "// 归一化" in zh, zh
        assert "comment needs en translation" in rep, rep

    @case("string literals with Han are untouched in both trees")
    def _():
        md = "```java\nSystem.out.println(\"均值: \" + mean);\n```\n"
        en, zh, _ = split_document(md)
        assert '"均值: "' in en and '"均值: "' in zh

    @case("bilingual table cells split")
    def _():
        md = ("| 后端 / Backend | 说明 / Description |\n"
              "|------|---------|\n"
              "| 纯 Java 标量实现 / Pure Java scalar | 无依赖 / none |\n")
        en, zh, _ = split_document(md)
        assert "纯 Java 标量实现" in zh and "Pure Java scalar" not in zh, zh
        assert "Pure Java scalar" in en and "纯 Java" not in en, en

    @case("Han-only table flagged for en")
    def _():
        md = "| 后端 | 说明 |\n|------|------|\n| SISD | 纯 Java 标量实现 |\n"
        en, zh, rep = split_document(md)
        assert "<!-- TODO-i18n" in en, en
        assert "纯 Java 标量实现" in zh, zh
        assert "translate to en" in rep, rep

    @case("inline bilingual list items split line-wise")
    def _():
        md = "1. Fork 本项目 / Fork this project\n2. 创建特性分支 / Create a feature branch\n"
        en, zh, _ = split_document(md)
        assert "1. Fork 本项目" in zh and "Fork this project" not in zh, zh
        assert "1. Fork this project" in en and "本项目" not in en, en

    @case("unbalanced-paren slash does not split (manual fix marker)")
    def _():
        md = "### 方式一：GitHub Packages（推荐 / Recommended）\n"
        en, zh, rep = split_document(md)
        assert "### 方式一：GitHub Packages（推荐 / Recommended）" in zh, zh
        assert TODO in en, en

    @case("mismatched pair lengths are not falsely paired")
    def _():
        md = "这一段中文非常长" * 10 + "。\n\nOK.\n"
        en, zh, rep = split_document(md)
        assert TODO in en and TODO in zh, (en, zh)

    @case("BOM is stripped")
    def _():
        en, zh, _ = split_document("﻿# 标题 / Title\n\nzh.\n\nen.\n")
        assert en.lstrip().startswith("# Title"), en

    failures = 0
    for name, fn in cases:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL  {name}: {e}")
        except Exception as e:  # noqa: BLE001 — self-test must report any breakage
            failures += 1
            print(f"ERROR {name}: {type(e).__name__}: {e}")
    print(f"{len(cases) - failures}/{len(cases)} passed")
    return 1 if failures else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", nargs="?", help="bilingual markdown file")
    ap.add_argument("--en-out", help="output path for the English version")
    ap.add_argument("--zh-out", help="output path for the Chinese version")
    ap.add_argument("--report", help="report path (default: target/doc-split-report/<en-out>.report.md)")
    ap.add_argument("--self-test", action="store_true", help="run embedded tests and exit")
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_tests()
    if not (args.input and args.en_out and args.zh_out):
        ap.error("input, --en-out and --zh-out are required unless --self-test")
    text = Path(args.input).read_text(encoding="utf-8")
    en, zh, report = split_document(text)
    Path(args.en_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.zh_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.en_out).write_text(en, encoding="utf-8")
    Path(args.zh_out).write_text(zh, encoding="utf-8")
    report_path = Path(args.report) if args.report else Path("target/doc-split-report") / (Path(args.en_out).name + ".report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    markers = (Path(args.en_out).read_text(encoding="utf-8").count(TODO)
               + Path(args.zh_out).read_text(encoding="utf-8").count(TODO))
    print(f"split {args.input}: en={len(en.splitlines())} lines, zh={len(zh.splitlines())} lines, "
          f"markers={markers}, report={report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Run self-test, verify it fails**

Run: `python scripts/split_bilingual_docs.py --self-test`
Expected: `ERROR` lines with `NameError: name 'split_document' is not defined`, exit code 1.

- [ ] **Step 3: Append the implementation**

Append the following implementation section **above** `def main(...)` (so `split_document` is defined before use; self-test function may stay where it is since it only runs after import completes — Python resolves names at call time):

```python
# ---------------------------------------------------------------------------
# Implementation
# ---------------------------------------------------------------------------

def has_han(s: str) -> bool:
    return bool(HAN.search(s))


def balanced_parens(s: str) -> bool:
    return (s.count("(") == s.count(")") and s.count("（") == s.count("）"))


def split_on_slash(text: str):
    """Split `中文 ... / English ...` at the first slash whose left side contains
    Han characters and whose right side is Han-free Latin with balanced
    parentheses. Returns (zh, en) or None."""
    for m in re.finditer(r"/", text):
        left, right = text[: m.start()], text[m.end():]
        if (has_han(left) and not has_han(right)
                and re.search(r"[A-Za-z]", right)
                and balanced_parens(left) and balanced_parens(right)):
            return left.rstrip(), right.lstrip()
    return None


def looks_like_translation(zh: str, en: str) -> bool:
    """True when Han paragraph `zh` is immediately followed by its English
    translation: comparable length and same link references."""
    if not has_han(zh) or has_han(en):
        return False
    ratio = len(en) / max(len(zh), 1)
    if not (0.35 <= ratio <= 3.0):
        return False
    return abs(len(LINK_RE.findall(zh)) - len(LINK_RE.findall(en))) <= 1


def parse_blocks(text: str):
    """Return list of (kind, lines) with kind in {code, heading, table, para}.
    Blank lines are separators and are not preserved (re-rendered uniformly)."""
    lines = text.splitlines()
    if lines and lines[0].startswith("﻿"):
        lines[0] = lines[0].lstrip("﻿")
    blocks = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if FENCE_OPEN.match(line):
            j = i + 1
            while j < n and not FENCE_CLOSE.match(lines[j]):
                j += 1
            j = min(j + 1, n)
            blocks.append(("code", lines[i:j]))
            i = j
        elif line.lstrip().startswith("#"):
            blocks.append(("heading", [line]))
            i += 1
        elif line.lstrip().startswith("|"):
            j = i
            while j < n and lines[j].lstrip().startswith("|"):
                j += 1
            blocks.append(("table", lines[i:j]))
            i = j
        elif not line.strip():
            i += 1
        else:
            j = i
            while (j < n and lines[j].strip() and not FENCE_OPEN.match(lines[j])
                   and not lines[j].lstrip().startswith(("#", "|"))):
                j += 1
            blocks.append(("para", lines[i:j]))
            i = j
    return blocks


def split_heading(line: str):
    """`## 中文 / English` -> (hashes, zh_title, en_title); else None."""
    m = HEADING_RE.match(line)
    if not m:
        return None
    sp = split_on_slash(m.group(3))
    if sp:
        return m.group(1), sp[0], sp[1]
    return None


def marker_heading(line: str) -> str:
    m = HEADING_RE.match(line)
    if m:
        return f"{m.group(1)} [{TODO}] {m.group(3)}"
    return line


def marker_para(kind: str, lines) -> list[str]:
    return [f"> **{TODO}:** untranslated {kind} block — original below:",
            *["> " + l for l in lines]]


def route_code(lines):
    """Copy code to both trees; split `// zh / en` comments line-wise.
    Returns (zh_lines, en_lines, report_note)."""
    zh_out, en_out, notes = [], [], []
    for ln in lines:
        if FENCE_OPEN.match(ln) or FENCE_CLOSE.match(ln):
            zh_out.append(ln)
            en_out.append(ln)
            continue
        if "//" in ln and has_han(ln):
            idx = ln.find("//")
            prefix, body = ln[: idx + 2], ln[idx + 2:]
            sp = split_on_slash(body)
            if sp:
                zh_out.append(prefix + " " + sp[0])
                en_out.append(prefix + " " + sp[1])
                continue
            zh_out.append(ln)
            en_out.append(f"{prefix} {TODO}: {body.strip()}")
            notes.append(f"comment needs en translation: {body.strip()[:60]}")
            continue
        zh_out.append(ln)
        en_out.append(ln)
    return zh_out, en_out, "; ".join(notes)


def split_table(rows):
    """Cell-wise bilingual split -> (zh_rows, en_rows); else None."""
    if len(rows) < 2 or not all(r.lstrip().startswith("|") for r in rows):
        return None
    zh_rows, en_rows = [], []
    for r in rows:
        body = r.strip()
        if re.match(r"^\|[\s:|-]+\|$", body):
            zh_rows.append(r)
            en_rows.append(r)
            continue
        if not body.endswith("|"):
            return None
        cells = body[1:-1].split("|")
        zcells, ecells = [], []
        for c in cells:
            if not has_han(c):
                zcells.append(c)
                ecells.append(c)
                continue
            sp = split_on_slash(c)
            if sp is None:
                return None
            zcells.append(sp[0])
            ecells.append(sp[1])
        zh_rows.append("|" + "|".join(zcells) + "|")
        en_rows.append("|" + "|".join(ecells) + "|")
    return zh_rows, en_rows


def route_list_block(lines):
    """Per-line bilingual list split -> (zh_lines, en_lines); None if any line
    is not a list item."""
    zh_out, en_out = [], []
    for ln in lines:
        m = LIST_ITEM_RE.match(ln)
        if not m:
            return None
        prefix, content = m.groups()
        sp = split_on_slash(content)
        if sp:
            zh_out.append(prefix + sp[0])
            en_out.append(prefix + sp[1])
        elif has_han(content):
            zh_out.append(ln)
            en_out.append(prefix + f"**{TODO}:** {content}")
        else:
            zh_out.append(prefix + f"**{TODO}:** {content}")
            en_out.append(ln)
    return zh_out, en_out


def split_document(text: str):
    """-> (en_text, zh_text, report_text)."""
    blocks = parse_blocks(text)
    en, zh, report = [], [], []
    i, n = 0, len(blocks)
    while i < n:
        kind, lines = blocks[i]
        if kind == "code":
            zl, el, note = route_code(lines)
            zh.append(zl)
            en.append(el)
            if note:
                report.append(f"[block {i} code] {note}")
            i += 1
        elif kind == "heading":
            line = lines[0]
            sp = split_heading(line)
            if sp:
                zh.append([f"{sp[0]} {sp[1]}"])
                en.append([f"{sp[0]} {sp[2]}"])
            elif has_han(line):
                zh.append([line])
                en.append([marker_heading(line)])
                report.append(f"[block {i} heading] translate to en: {line.strip()}")
            else:
                zh.append([line])
                en.append([line])
            i += 1
        elif kind == "table":
            st = split_table(lines)
            if st:
                zh.append(st[0])
                en.append(st[1])
            elif has_han("\n".join(lines)):
                zh.append(lines)
                en.append([f"<!-- {TODO}: translate this table -->", *lines])
                report.append(f"[block {i} table] translate to en ({len(lines)} rows)")
            else:
                zh.append(lines)
                en.append(lines)
            i += 1
        else:  # para
            # 1) translation pair with the next block
            if i + 1 < n and blocks[i + 1][0] == "para":
                a, b = "\n".join(lines), "\n".join(blocks[i + 1][1])
                if looks_like_translation(a, b):
                    zh.append(lines)
                    en.append(blocks[i + 1][1])
                    i += 2
                    continue
                if looks_like_translation(b, a):
                    en.append(lines)
                    zh.append(blocks[i + 1][1])
                    i += 2
                    continue
            # 2) uniform inline-bilingual list
            if all(LIST_ITEM_RE.match(l) for l in lines):
                lb = route_list_block(lines)
                zh.append(lb[0])
                en.append(lb[1])
                report.append(f"[block {i} list] review line-level splits")
                i += 1
                continue
            # 3) single-line slash split
            if len(lines) == 1:
                sp = split_on_slash(lines[0])
                if sp:
                    zh.append([sp[0]])
                    en.append([sp[1]])
                    i += 1
                    continue
            # 4) unpaired prose
            a = "\n".join(lines)
            if has_han(a):
                zh.append(lines)
                en.append(marker_para("zh", lines))
                report.append(f"[block {i} para] translate to en: {lines[0][:60]}")
            else:
                en.append(lines)
                zh.append(marker_para("en", lines))
                report.append(f"[block {i} para] translate to zh: {lines[0][:60]}")
            i += 1
    return render(en), render(zh), render_report(report, blocks)


def render(parts) -> str:
    if not parts:
        return ""
    return "\n\n".join("\n".join(g).rstrip() for g in parts).strip() + "\n"


def render_report(entries, blocks) -> str:
    head = [f"# split report — {len(entries)} item(s), {len(blocks)} block(s)", ""]
    return "\n".join(head + entries).rstrip() + "\n"
```

Insert this implementation section **before** the final `if __name__ == "__main__":` line (definition order does not matter for the self-test — names resolve at call time — but keeping implementation above the entry point reads better).

- [ ] **Step 4: Run self-test, verify all 14 cases pass**

Run: `python scripts/split_bilingual_docs.py --self-test`
Expected: 14× `PASS`, final line `14/14 passed`, exit code 0.

If any case fails: fix the implementation (not the test) per CLAUDE.md §7f, re-run until green.

- [ ] **Step 5: Smoke test on a real doc**

Run:
```bash
python scripts/split_bilingual_docs.py docs/Vector-Operations.md \
  --en-out target/doc-split-report/smoke/Vector-Operations.en.md \
  --zh-out target/doc-split-report/smoke/Vector-Operations.zh.md
grep -c "TODO-i18n" target/doc-split-report/smoke/Vector-Operations.en.md || true
head -20 target/doc-split-report/smoke/Vector-Operations.en.md
```
Expected: exit 0; a report file is written under `target/doc-split-report/`; the English head shows `## Overview` (not `概述`); markers count > 0 only if unpaired blocks exist (report tells you which).

- [ ] **Step 6: Commit**

```bash
git add scripts/split_bilingual_docs.py
git commit -m "feat(docs): add bilingual markdown split script with self-test

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 2: Link checker `scripts/check_doc_links.py`

**Files:**
- Create: `scripts/check_doc_links.py`

- [ ] **Step 1: Write the file (self-test included, implementation complete)**

```python
#!/usr/bin/env python3
"""Validate (and optionally repair) relative links in the documentation trees.

Usage:
    python scripts/check_doc_links.py [--fix] [--include-legacy] [PATH ...]
    python scripts/check_doc_links.py --self-test

Default targets: README.md README.zh-CN.md docs/en docs/zh.
--fix rewrites every resolvable-but-wrong link to its canonical target,
preferring the in-tree copy, then the legacy docs/ location, then the
repository root. Exit code: 0 = all links resolve, 1 = unresolved links remain.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path

SKIP_URL = re.compile(r"^(?:[a-z][a-z0-9+.-]*:|#)", re.I)
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)")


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
    stripped = Path(*[seg for seg in Path(clean).parts if seg != ".."])
    out: list[Path] = []
    if tree:
        out.append((root / "docs" / tree / stripped).resolve())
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


def check_file(file: Path, root: Path, fix: bool):
    """-> (broken: list[str], fixed: list[str])"""
    broken, fixed = [], []
    text = file.read_text(encoding="utf-8")
    lines = text.splitlines()
    tree = tree_of(file.relative_to(root)) if file.is_absolute() else tree_of(file)
    changes = []
    for lineno, line in enumerate(lines, 1):
        for m in LINK.finditer(line):
            url = m.group(1)
            if SKIP_URL.match(url):
                continue
            clean, sep, anchor = url.partition("#")
            if not clean:
                continue  # pure anchor
            rel = candidates(clean, file, tree, root)
            existing = next((p for p in rel if p.exists()), None)
            if existing is None:
                broken.append(f"{file}:{lineno}: broken link ({url})")
                continue
            want = rel_link(existing, file) + (sep + anchor if sep else "")
            if want != url:
                if fix:
                    changes.append((url, want))
                    fixed.append(f"{file}:{lineno}: {url} -> {want}")
                else:
                    broken.append(f"{file}:{lineno}: wrong link ({url}, should be {want})")
    if fix and changes:
        for url, want in changes:
            text = text.replace(f"]({url})", f"]({want})")
        file.write_text(text, encoding="utf-8")
    return broken, fixed


def collect(targets: list[str], root: Path, include_legacy: bool) -> list[Path]:
    files = []
    for t in targets:
        p = root / t
        if p.is_file() and p.suffix == ".md":
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*.md")))
    if include_legacy:
        files.extend(sorted((root / "docs").glob("*.md")))
        files.extend(sorted((root / "docs" / "examples").glob("*.md")))
    # unique, stable
    seen, out = set(), []
    for f in files:
        r = f.resolve()
        if r not in seen:
            seen.add(r)
            out.append(f)
    return out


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
    files = [f for f in collect(targets, root, args.include_legacy) if f.exists()]
    if not files:
        print("no markdown files matched (run after the target files exist)")
        return 0
    broken, fixed = [], []
    for f in files:
        b, x = check_file(f, root, args.fix)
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
```

- [ ] **Step 2: Run self-test**

Run: `python scripts/check_doc_links.py --self-test`
Expected: 6× `PASS`, `self-test failures: 0`, exit 0. Fix implementation (not tests) on failure.

- [ ] **Step 3: Commit**

```bash
git add scripts/check_doc_links.py
git commit -m "feat(docs): add migration-aware doc link checker with --fix

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 3: `DocSnippetExtractor` (TDD)

**Files:**
- Create: `src/test/java/com/yishape/lab/docs/DocSnippetExtractorTest.java`
- Create: `src/test/java/com/yishape/lab/docs/DocSnippetExtractor.java`

- [ ] **Step 1: Write the failing tests**

```java
package com.yishape.lab.docs;

import java.util.List;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class DocSnippetExtractorTest {

    private static final String COMPLETE = """
            ```java
            public class VectorBasicExample {
                public static void main(String[] args) {
                    System.out.println("hi");
                }
            }
            ```
            """;

    @Test
    void extractsCompleteExampleWithUniqueClassName() {
        List<DocSnippetExtractor.Snippet> snippets =
                DocSnippetExtractor.extract(COMPLETE, "docs/en/Vector-Examples.md");
        assertEquals(1, snippets.size());
        DocSnippetExtractor.Snippet s = snippets.get(0);
        assertNotEquals("VectorBasicExample", s.className());
        assertTrue(s.className().startsWith("DocSnip"));
        assertTrue(s.code().contains("class " + s.className()));
        assertFalse(s.code().contains("class VectorBasicExample"));
    }

    @Test
    void skipsFragmentsWithoutMain() {
        String md = """
                ```java
                IVector<Double> v = Linalg.vector(new double[]{1.0});
                ```
                """;
        assertTrue(DocSnippetExtractor.extract(md, "x.md").isEmpty());
    }

    @Test
    void skipsSnippetsWithPackageDeclaration() {
        String md = """
                ```java
                package com.example;
                public class A { public static void main(String[] a) {} }
                ```
                """;
        assertTrue(DocSnippetExtractor.extract(md, "x.md").isEmpty());
    }

    @Test
    void sameClassInDifferentFilesGetsDifferentNames() {
        String md = "```java\npublic class Foo { public static void main(String[] a) {} }\n```";
        String a = DocSnippetExtractor.extract(md, "docs/en/A.md").get(0).className();
        String b = DocSnippetExtractor.extract(md, "docs/zh/A.md").get(0).className();
        assertNotEquals(a, b);
    }

    @Test
    void onlyJavaFencesAreConsidered() {
        String md = """
                ```python
                print("not java")
                ```
                """;
        assertTrue(DocSnippetExtractor.extract(md, "x.md").isEmpty());
    }
}
```

- [ ] **Step 2: Run tests, verify compilation failure**

Run: `mvn test -Dtest=DocSnippetExtractorTest -q`
Expected: BUILD FAILURE — `cannot find symbol: class DocSnippetExtractor`.

- [ ] **Step 3: Implement the extractor**

```java
package com.yishape.lab.docs;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Extracts complete, compilable examples (public class + main, no package
 * declaration) from markdown documents. Each snippet's class is renamed to a
 * unique {@code DocSnip<hex>} so the same original class name appearing in
 * en/zh trees (or different files) never collides at compile time.
 */
public final class DocSnippetExtractor {

    /** source label, fence ordinal within that source, class name, renamed code */
    public record Snippet(String source, int index, String className, String code) {}

    private static final Pattern FENCE_OPEN = Pattern.compile("^\\s*```java\\s*$");
    private static final Pattern FENCE_CLOSE = Pattern.compile("^\\s*```\\s*$");
    private static final Pattern CLASS = Pattern.compile(
            "public\\s+(?:final\\s+|abstract\\s+)?class\\s+(\\w+)");
    private static final Pattern MAIN = Pattern.compile("public\\s+static\\s+void\\s+main\\s*\\(");
    private static final Pattern PACKAGE = Pattern.compile("^\\s*package\\s", Pattern.MULTILINE);

    private DocSnippetExtractor() {}

    public static List<Snippet> extract(String markdown, String sourceLabel) {
        List<Snippet> out = new ArrayList<>();
        String[] lines = markdown.split("\n", -1);
        int i = 0;
        int fenceOrdinal = 0;
        while (i < lines.length) {
            if (FENCE_OPEN.matcher(lines[i]).matches()) {
                int ordinal = fenceOrdinal++;
                int start = i + 1;
                int j = start;
                while (j < lines.length && !FENCE_CLOSE.matcher(lines[j]).matches()) {
                    j++;
                }
                if (j < lines.length) {
                    String body = String.join("\n", java.util.Arrays.copyOfRange(lines, start, j));
                    Matcher cm = CLASS.matcher(body);
                    if (cm.find() && MAIN.matcher(body).find()
                            && !PACKAGE.matcher(body).find()) {
                        String original = cm.group(1);
                        String unique = "DocSnip" + Long.toHexString(
                                (sourceLabel + "#" + ordinal).hashCode() & 0xFFFFFFFFL);
                        String renamed = body.replaceAll(
                                "\\b" + Pattern.quote(original) + "\\b", unique);
                        out.add(new Snippet(sourceLabel, ordinal, unique, renamed));
                    }
                }
                i = j + 1;
            } else {
                i++;
            }
        }
        return out;
    }
}
```

- [ ] **Step 4: Run tests, verify pass**

Run: `mvn test -Dtest=DocSnippetExtractorTest -q`
Expected: `Tests run: 5, Failures: 0, Errors: 0` — BUILD SUCCESS.

- [ ] **Step 5: Commit**

```bash
git add src/test/java/com/yishape/lab/docs/DocSnippetExtractor.java src/test/java/com/yishape/lab/docs/DocSnippetExtractorTest.java
git commit -m "test(docs): doc snippet extractor with unique class renaming

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 4: `DocSnippetCompiler` + `DocExampleCompileTest` (TDD)

**Files:**
- Create: `src/test/java/com/yishape/lab/docs/DocSnippetCompilerTest.java`
- Create: `src/test/java/com/yishape/lab/docs/DocSnippetCompiler.java`
- Create: `src/test/java/com/yishape/lab/docs/DocExampleCompileTest.java`

- [ ] **Step 1: Write failing compiler tests**

```java
package com.yishape.lab.docs;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class DocSnippetCompilerTest {

    private static DocSnippetExtractor.Snippet snippet(String source, int idx, String name, String code) {
        return new DocSnippetExtractor.Snippet(source, idx, name, code);
    }

    @Test
    void compilesValidSnippet() throws IOException {
        var s = snippet("t.md", 0, "DocSnipA",
                "public class DocSnipA { public static void main(String[] a) { System.out.println(1); } }");
        var errors = DocSnippetCompiler.compile(List.of(s), Path.of("target/doc-snippet-selftest"));
        assertTrue(errors.isEmpty(), () -> String.join("\n", errors));
    }

    @Test
    void reportsErrorsAttributedToSourceFile() {
        var s = snippet("docs/en/Bad.md", 3, "DocSnipB",
                "public class DocSnipB { public static void main(String[] a) { undefinedMethod(); } }");
        var errors = DocSnippetCompiler.compile(List.of(s), Path.of("target/doc-snippet-selftest"));
        assertFalse(errors.isEmpty());
        assertTrue(errors.stream().anyMatch(e -> e.contains("docs/en/Bad.md")),
                () -> String.join("\n", errors));
    }

    @Test
    void emptyInputIsNoop() throws IOException {
        assertTrue(DocSnippetCompiler.compile(List.of(), Path.of("target/doc-snippet-selftest")).isEmpty());
    }
}
```

- [ ] **Step 2: Run, verify compilation failure**

Run: `mvn test -Dtest=DocSnippetCompilerTest -q`
Expected: BUILD FAILURE — `cannot find symbol: class DocSnippetCompiler`.

- [ ] **Step 3: Implement the compiler**

```java
package com.yishape.lab.docs;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Pattern;
import javax.tools.Diagnostic;
import javax.tools.DiagnosticCollector;
import javax.tools.JavaCompiler;
import javax.tools.JavaFileObject;
import javax.tools.StandardJavaFileManager;
import javax.tools.ToolProvider;

/** Compiles extracted doc snippets with the JDK compiler and maps diagnostics
 * back to the originating markdown file. */
public final class DocSnippetCompiler {

    private DocSnippetCompiler() {}

    public static List<String> compile(List<DocSnippetExtractor.Snippet> snippets, Path outDir)
            throws IOException {
        if (snippets.isEmpty()) {
            return List.of();
        }
        Files.createDirectories(outDir);
        Map<String, String> originByClass = new HashMap<>();
        List<Path> sources = new ArrayList<>();
        for (var s : snippets) {
            Path file = outDir.resolve(s.className() + ".java");
            Files.writeString(file, s.code());
            sources.add(file);
            originByClass.put(s.className(), s.source() + " (block #" + s.index() + ")");
        }
        JavaCompiler javac = ToolProvider.getSystemJavaCompiler();
        if (javac == null) {
            return List.of("JDK compiler unavailable — run tests on a JDK, not a JRE");
        }
        DiagnosticCollector<JavaFileObject> diags = new DiagnosticCollector<>();
        List<String> errors = new ArrayList<>();
        try (StandardJavaFileManager fm = javac.getStandardFileManager(diags, null, null)) {
            Iterable<? extends JavaFileObject> units = fm.getJavaFileObjectsFromPaths(sources);
            List<String> options = List.of("-d", outDir.toString(), "-classpath", classpath());
            boolean ok = javac.getTask(null, fm, diags, options, null, units).call();
            if (!ok) {
                for (Diagnostic<? extends JavaFileObject> d : diags.getDiagnostics()) {
                    if (d.getKind() != Diagnostic.Kind.ERROR) {
                        continue;
                    }
                    String src = d.getSource() == null ? "<unknown>" : Path.of(d.getSource().getName()).getFileName().toString();
                    String cls = src.endsWith(".java") ? src.substring(0, src.length() - 5) : src;
                    String origin = originByClass.getOrDefault(cls, src);
                    errors.add(origin + ":" + d.getLineNumber() + ": " + d.getMessage(null));
                }
            }
        }
        return errors;
    }

    private static String classpath() {
        // Surefire may expose only a manifest-only booter jar in java.class.path,
        // so the project output dirs are appended explicitly.
        String cp = System.getProperty("java.class.path", "");
        List<String> parts = new ArrayList<>(List.of(cp.split(Pattern.quote(java.io.File.pathSeparator))));
        for (String extra : new String[] {"target/classes", "target/test-classes"}) {
            if (Files.isDirectory(Path.of(extra)) && !parts.contains(extra)) {
                parts.add(extra);
            }
        }
        return String.join(java.io.File.pathSeparator, parts);
    }
}
```

- [ ] **Step 4: Run compiler tests, verify pass**

Run: `mvn test -Dtest=DocSnippetCompilerTest -q`
Expected: `Tests run: 3, Failures: 0` — BUILD SUCCESS.

- [ ] **Step 5: Write the integration test**

```java
package com.yishape.lab.docs;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Compiles every complete example embedded in the documentation trees.
 * Skips are surfaced (never silent): JUnit reports the assumption message.
 */
class DocExampleCompileTest {

    @Test
    void allCompleteDocExamplesCompile() throws IOException {
        Assumptions.assumeFalse("false".equals(System.getProperty("yishape.docs.compile")),
                "skipped: -Dyishape.docs.compile=false");
        Path docs = Path.of("docs");
        Assumptions.assumeTrue(Files.isDirectory(docs),
                "skipped: docs/ directory not found");

        List<DocSnippetExtractor.Snippet> snippets = new ArrayList<>();
        for (String tree : List.of("en", "zh")) {
            Path dir = docs.resolve(tree);
            if (!Files.isDirectory(dir)) {
                continue; // tree not created yet (batch 0) — 0 snippets is a valid pass
            }
            try (Stream<Path> walk = Files.walk(dir)) {
                for (Path p : walk.filter(x -> x.toString().endsWith(".md")).toList()) {
                    snippets.addAll(DocSnippetExtractor.extract(
                            Files.readString(p), p.toString().replace('\\', '/')));
                }
            }
        }
        List<String> errors = DocSnippetCompiler.compile(snippets, Path.of("target/doc-examples"));
        assertTrue(errors.isEmpty(),
                () -> "doc examples failed to compile:\n" + String.join("\n", errors));
    }
}
```

- [ ] **Step 6: Run all three doc test classes together**

Run: `mvn test -Dtest='DocSnippet*Test,DocExampleCompileTest' -q`
Expected: BUILD SUCCESS (batch 0: 0 snippets in `docs/en|zh` — vacuous pass; the machinery itself is proven by `DocSnippetCompilerTest`).

- [ ] **Step 7: Commit**

```bash
git add src/test/java/com/yishape/lab/docs/DocSnippetCompiler.java src/test/java/com/yishape/lab/docs/DocSnippetCompilerTest.java src/test/java/com/yishape/lab/docs/DocExampleCompileTest.java
git commit -m "test(docs): compile harness for complete doc code examples

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 5: Split and polish the root README

**Files:**
- Modify: `README.md` (becomes English)
- Create: `README.zh-CN.md`

**Pre-existing uncommitted changes:** `README.md` currently carries intentional local edits (repository URL switched to Gitea, version bumped to 0.6.0 — `git diff README.md`). The split operates on the working-tree content, so those edits are preserved and will be folded into this task's commit. Do not revert them.

- [ ] **Step 1: Run the split script**

```bash
python scripts/split_bilingual_docs.py README.md \
  --en-out .split-tmp/README.en.md \
  --zh-out .split-tmp/README.zh.md \
  --report target/doc-split-report/README.report.md
```
Expected: prints line counts and marker count; report written.

- [ ] **Step 2: Place outputs**

```bash
mv .split-tmp/README.zh.md README.zh-CN.md
mv .split-tmp/README.en.md README.md
rmdir .split-tmp
```
Expected: `README.md` is now mostly English (with TODO-i18n markers), `README.zh-CN.md` is mostly Chinese. Old content remains recoverable from git history (`git show HEAD:README.md`).

- [ ] **Step 3: Read the report and fix known structural items in `README.md`**

```bash
cat target/doc-split-report/README.report.md
```

Apply these **exact** edits to `README.md` (English):

1. Title → `# YiShape-Math` (drop `易形数学` if the script routed the whole title line to zh — the H1 `# YiShape-Math 易形数学` has no slash, so en side will carry `[TODO-i18n]`; replace the H1 line outright with `# YiShape-Math`).
2. Insert language switcher between badges and first heading:
   ```markdown
   **English** | [简体中文](README.zh-CN.md)
   ```
3. `### [TODO-i18n] 核心模块` → `### Core Modules`; image alt → `![Core modules mindmap](docs/images/mindmap.png)`.
4. `Test env: Java 21` → `Test env: Java 25`.
5. In the intro paragraph: `via SIMD, Rust native backend support, BLAS3, and column-major computation paradigms` → `via SIMD, Rust native backend support, and BLAS3` (drop the column-major claim).
6. Facade table `AD` row: remove `, HPC bridge` from the English cell (and `、HPC桥接` in the zh file's cell).
7. AD graph-tools bullet: remove `HPC execution bridge` (and `HPC 执行桥接` in zh).
8. `## Extentions` → `## Extensions` (the zh heading `## 扩展计算` stays).
9. `Statsistics` → `Statistics` (2 occurrences: core-classes list and usage-examples list).
10. `docs/DML/README.md` → `docs/DML-Operations.md` (2 links on that line).

- [ ] **Step 4: Same known fixes in `README.zh-CN.md`**

1. Title → `# YiShape-Math 易形数学`.
2. Insert switcher after badges:
   ```markdown
   [English](README.md) | **简体中文**
   ```
3. `### [TODO-i18n] 核心模块` → `### 核心模块`.
4. Intro paragraph: remove `、列主序计算范式` (the Chinese intro says `BLAS3及列主序计算范式等` → `BLAS3 等`).
5. Remove `、HPC桥接` (AD facade row) and `HPC 执行桥接` (graph tools bullet).
6. Fix `Statsistics` → `Statistics` and `docs/DML/README.md` → `docs/DML-Operations.md` (same two links).

- [ ] **Step 5: Work the report to zero markers (both files)**

```bash
grep -n "TODO-i18n" README.md
grep -n "TODO-i18n" README.zh-CN.md
```
For every hit: translate the quoted original into the file's language and remove the marker (for `> **TODO-i18n:**` blockquotes, replace the whole blockquote with the translated paragraph; for `<!-- TODO-i18n: translate this table -->` + table, translate table cells then delete the comment line; for `## [TODO-i18n]` headings, translate the heading). Re-run both greps — **both must output nothing**.

Note: the changelog section has many `- 中文 / English` lines that the script's line-split already handled; entries that did NOT split (double-slash lines like `- **Bug Fixes** / **Bug Fixes**: 修复了... / Bug fixes...`) appear as markers — keep only the file-language half of each entry (drop the other language's text, do not leave both).

- [ ] **Step 6: Sweep code comments in both files**

```bash
grep -n '//.*[一-鿿]' README.md     # must end up empty
```
Each hit in `README.md` is a Han-only comment the script marked as `// TODO-i18n: <original>` — replace with an English comment. Chinese comments in `README.zh-CN.md` are fine as-is. String literals like `"均值: "` are allowed to stay (spec exemption); verify each remaining Han occurrence in `README.md` is inside a string literal:

```bash
grep -n '[一-鿿]' README.md
```
Review every line: string literal → keep; anything else (alt text, prose, comments) → translate/remove.

- [ ] **Step 7: Stale-content sweep (both files)**

```bash
grep -n 'Statsistics\|Extentions\|Java 21\|column-major\|列主序\|HPC execution bridge\|HPC桥接\|HPC 执行桥接\|DML/README' README.md README.zh-CN.md
```
Expected: no output. If hits remain, fix them (they may appear in places not covered by Step 3/4).

- [ ] **Step 8: Link check both READMEs**

```bash
python scripts/check_doc_links.py README.md README.zh-CN.md
python scripts/check_doc_links.py --fix README.md README.zh-CN.md
python scripts/check_doc_links.py README.md README.zh-CN.md
```
Expected: first run reports at most the known-unfixable leftovers; after `--fix`, final run exits 0. (At batch 0 no topic docs are migrated, so `docs/X.md` links stay unchanged.)

- [ ] **Step 9: Commit**

```bash
git add README.md README.zh-CN.md
git commit -m "docs: split root README into English and Chinese versions

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 6: New documentation indexes `docs/en/README.md` + `docs/zh/README.md`

**Files:**
- Create: `docs/en/README.md`
- Create: `docs/zh/README.md`
- Delete: `docs/README.md` (`git rm` — tracked, safe)

- [ ] **Step 1: Write `docs/en/README.md` (complete content)**

```markdown
# YiShape-Math Documentation

**English** | [简体中文](../zh/README.md)

Conceptual guides, API summaries, and runnable example snippets for the
[`yishape-math`](../../README.md) library. The repository root
[`README.md`](../../README.md) covers the project overview, feature list,
and installation.

> **Migration note:** topic guides are moving from `docs/` into `docs/en/`
> and `docs/zh/` one batch at a time. Until a guide migrates, its link
> points to the legacy bilingual file in `docs/`.

## Quick Start

1. Read [Quick Start](../../README.md#quick-start) in the root README
   (Java 25+, Maven 3.6+).
2. Follow the learning path below.

## Suggested learning path

1. **Overview** — [Key Functions](../../README.md#key-functions) and
   [Quick Start](../../README.md#quick-start) in the root README.
2. **Vectors → matrices** — [Vector-Operations.md](Vector-Operations.md) with
   [Vector examples](examples/Vector-Examples.md), then
   [Matrix-Operations.md](Matrix-Operations.md) with
   [Matrix examples](examples/Matrix-Examples.md). Use `Linalg`, `IMatrix`,
   and `IVector` as the main linear algebra entry points; broadcasting and
   `.npy` quick references open `examples/Matrix-Examples.md`.
3. **Math utilities** — [Math-Utilities.md](Math-Utilities.md) with
   [examples](examples/Math-Utilities-Examples.md) (`RereMathUtil`).
4. **Topic deep dives** (any order):
   - Statistics: [Statistics-Operations.md](Statistics-Operations.md) with [examples](examples/Statistics-Examples.md) (`Stats`)
   - Optimization: [Optimization-Algorithms.md](Optimization-Algorithms.md) with [examples](examples/Optimization-Examples.md)
   - Autodiff: [Autodiff-Reference.md](Autodiff-Reference.md) with [examples](examples/Autodiff-Examples.md) (`AD`)
   - Multi-criteria LP: [MCLP-Operations.md](MCLP-Operations.md) with [examples](examples/MCLP-Examples.md) (`Opts.mclp`)
   - Multi-criteria QP: [MCQP-Operations.md](MCQP-Operations.md) (`Opts.mcqp`)
   - Machine learning: [Machine-Learning.md](Machine-Learning.md) with [examples](examples/Machine-Learning-Examples.md) (`ML`)
   - Distance metric learning: [DML-Operations.md](DML-Operations.md) with [examples](examples/DML-Examples.md) (`ML.dml`, includes the proprietary DDML algorithm)
   - DataFrame: [DataFrame-Operations.md](DataFrame-Operations.md) with [examples](examples/DataFrame-Examples.md) (`com.yishape.lab.math.data`)
   - Visualization: [Visualization-Plotting.md](Visualization-Plotting.md) with [examples](examples/Visualization-Plotting-Examples.md) (`Plots`)
   - Time series: [Time-Series-Analysis.md](Time-Series-Analysis.md) with [examples](examples/Time-Series-Examples.md)
   - Signal processing: [Signal-Processing.md](Signal-Processing.md) with [examples](examples/Signal-Processing-Examples.md)
   - Audio: [Audio-Operations.md](Audio-Operations.md) with [examples](examples/Audio-Examples.md)
5. **API details** — [API-Reference.md](API-Reference.md) alongside the source code.

## Files

| Document | Description |
|----------|-------------|
| [API-Reference.md](API-Reference.md) | Public API and module index |
| [API-DESIGN-PHILOSOPHY.md](API-DESIGN-PHILOSOPHY.md) | API design philosophy |
| [Vector-Operations.md](Vector-Operations.md) | Vector API; `dot(IMatrix)` ≡ `mmul(IMatrix)` |
| [Matrix-Operations.md](Matrix-Operations.md) | Matrix API; NumPy `np.dot` mapping |
| [Math-Utilities.md](Math-Utilities.md) | Math utilities |
| [Complex-Operations.md](Complex-Operations.md) | Complex vector operations |
| [Sparse-Operations.md](Sparse-Operations.md) | Sparse matrix operations |
| [Statistics-Operations.md](Statistics-Operations.md) | Statistics and distributions |
| [Machine-Learning.md](Machine-Learning.md) | Machine learning overview |
| [DML-Operations.md](DML-Operations.md) | Distance metric learning (incl. DDML) |
| [Optimization-Algorithms.md](Optimization-Algorithms.md) | Optimization and linear programming |
| [MCLP-Operations.md](MCLP-Operations.md) | Multi-criteria linear programming |
| [MCQP-Operations.md](MCQP-Operations.md) | Multi-criteria quadratic programming |
| [Autodiff-Reference.md](Autodiff-Reference.md) | Automatic differentiation reference |
| [DataFrame-Operations.md](DataFrame-Operations.md) | DataFrame |
| [Visualization-Plotting.md](Visualization-Plotting.md) | Plotting |
| [Time-Series-Analysis.md](Time-Series-Analysis.md) | Time series |
| [Signal-Processing.md](Signal-Processing.md) | Signal processing |
| [Audio-Operations.md](Audio-Operations.md) | Audio analysis |
| [HPC-Performance.md](HPC-Performance.md) | HPC / SIMD / SISD backends and selection guide |
| [YSD-Model-Serialization.md](YSD-Model-Serialization.md) | YSD model serialization |
| [op_schema.md](op_schema.md) | Native graph op schema |
| [examples/](examples/) | Topic example snippets |

## Notes on example code

- Many classes in `examples/*.md` are **full compilable examples** (`main` +
  imports); some sections are **excerpts** — add imports from earlier in the
  same file or follow the first complete example.
- File-path examples (e.g. `readCsv("employees.csv")`) need the file in the
  working directory or an updated path.
- Prefer `Linalg.vector` / `Linalg.matrix` for vectors and matrices, matching
  the examples.
```

- [ ] **Step 2: Write `docs/zh/README.md` (complete content)**

```markdown
# YiShape-Math 文档索引

[English](../en/README.md) | **简体中文**

本目录包含 `yishape-math` 库的概念说明、API 摘要与可运行示例（`examples/`）。
仓库根目录的 [`README.zh-CN.md`](../../README.zh-CN.md) 提供项目简介、功能列表与安装方式。

> **迁移说明**：主题文档正分批从 `docs/` 迁入 `docs/en/` 与 `docs/zh/`。
> 尚未迁移的文档，链接仍指向 `docs/` 下的中英混排原文件。

## 快速开始

1. 阅读根目录 [`README.zh-CN.md`](../../README.zh-CN.md) 的
   [快速开始](../../README.zh-CN.md#快速开始)（Java 25+、Maven 3.6+）。
2. 按下面的学习路径阅读文档。

## 建议学习路径（初学者）

1. **总览**：根目录 [`README.zh-CN.md`](../../README.zh-CN.md) 的
   [主要功能](../../README.zh-CN.md#主要功能)与
   [快速开始](../../README.zh-CN.md#快速开始)。
2. **向量 → 矩阵**：[Vector-Operations.md](Vector-Operations.md) +
   [向量示例](examples/Vector-Examples.md)，再读
   [Matrix-Operations.md](Matrix-Operations.md) +
   [矩阵示例](examples/Matrix-Examples.md)。线性代数以 `Linalg`、`IMatrix`、
   `IVector` 为主入口；广播与 `.npy` 速查见 `examples/Matrix-Examples.md` 文首。
3. **数学工具**：[Math-Utilities.md](Math-Utilities.md) +
   [示例](examples/Math-Utilities-Examples.md)（`RereMathUtil`）。
4. **按主题深入**（顺序可调整）：
   - 统计：[Statistics-Operations.md](Statistics-Operations.md) + [示例](examples/Statistics-Examples.md)（`Stats`）
   - 优化：[Optimization-Algorithms.md](Optimization-Algorithms.md) + [示例](examples/Optimization-Examples.md)
   - 自动微分：[Autodiff-Reference.md](Autodiff-Reference.md) + [示例](examples/Autodiff-Examples.md)（`AD`）
   - 多目标线性规划：[MCLP-Operations.md](MCLP-Operations.md) + [示例](examples/MCLP-Examples.md)（`Opts.mclp`）
   - 多目标二次规划：[MCQP-Operations.md](MCQP-Operations.md)（`Opts.mcqp`）
   - 机器学习：[Machine-Learning.md](Machine-Learning.md) + [示例](examples/Machine-Learning-Examples.md)（`ML`）
   - 距离度量学习：[DML-Operations.md](DML-Operations.md) + [示例](examples/DML-Examples.md)（`ML.dml`，含自主研发算法 DDML）
   - 数据框：[DataFrame-Operations.md](DataFrame-Operations.md) + [示例](examples/DataFrame-Examples.md)（`com.yishape.lab.math.data`）
   - 可视化：[Visualization-Plotting.md](Visualization-Plotting.md) + [示例](examples/Visualization-Plotting-Examples.md)（`Plots`）
   - 时间序列：[Time-Series-Analysis.md](Time-Series-Analysis.md) + [示例](examples/Time-Series-Examples.md)
   - 信号处理：[Signal-Processing.md](Signal-Processing.md) + [示例](examples/Signal-Processing-Examples.md)
   - 音频：[Audio-Operations.md](Audio-Operations.md) + [示例](examples/Audio-Examples.md)
5. **查阅接口细节**：[API-Reference.md](API-Reference.md)（与源码对照使用）。

## 文档文件一览

| 文档 | 说明 |
|------|------|
| [API-Reference.md](API-Reference.md) | 公共 API 与模块索引 |
| [API-DESIGN-PHILOSOPHY.md](API-DESIGN-PHILOSOPHY.md) | API 设计哲学 |
| [Vector-Operations.md](Vector-Operations.md) | 向量接口；`dot(IMatrix)` ≡ `mmul(IMatrix)` |
| [Matrix-Operations.md](Matrix-Operations.md) | 矩阵接口；NumPy `np.dot` 对照 |
| [Math-Utilities.md](Math-Utilities.md) | 数学工具类 |
| [Complex-Operations.md](Complex-Operations.md) | 复数向量运算 |
| [Sparse-Operations.md](Sparse-Operations.md) | 稀疏矩阵运算 |
| [Statistics-Operations.md](Statistics-Operations.md) | 统计与分布 |
| [Machine-Learning.md](Machine-Learning.md) | 机器学习概述 |
| [DML-Operations.md](DML-Operations.md) | 距离度量学习（含 DDML） |
| [Optimization-Algorithms.md](Optimization-Algorithms.md) | 优化与线性规划 |
| [MCLP-Operations.md](MCLP-Operations.md) | 多目标线性规划 |
| [MCQP-Operations.md](MCQP-Operations.md) | 多目标二次规划 |
| [Autodiff-Reference.md](Autodiff-Reference.md) | 自动微分 API 参考 |
| [DataFrame-Operations.md](DataFrame-Operations.md) | DataFrame 数据框 |
| [Visualization-Plotting.md](Visualization-Plotting.md) | 绘图 |
| [Time-Series-Analysis.md](Time-Series-Analysis.md) | 时间序列 |
| [Signal-Processing.md](Signal-Processing.md) | 信号处理 |
| [Audio-Operations.md](Audio-Operations.md) | 音频分析 |
| [HPC-Performance.md](HPC-Performance.md) | HPC / SIMD / SISD 后端选择指南 |
| [YSD-Model-Serialization.md](YSD-Model-Serialization.md) | YSD 模型序列化 |
| [op_schema.md](op_schema.md) | 原生计算图算子协议 |
| [examples/](examples/) | 各主题示例代码片段 |

## 使用示例代码时的注意

- 许多 `examples/*.md` 中的类为**完整可编译示例**（含 `main` 与 `import`）；
  部分小节为**节选**，需在同一文件靠前位置补齐 `import`，或参考首节完整示例。
- 依赖文件路径的示例（如 `readCsv("employees.csv")`）需在运行目录放置
  对应文件或改为实际路径。
- 向量与矩阵优先使用 `Linalg.vector` / `Linalg.matrix`，与文档示例保持一致。
```

- [ ] **Step 3: Remove the old index and normalize links**

```bash
git rm docs/README.md
python scripts/check_doc_links.py --fix docs/en/README.md docs/zh/README.md
python scripts/check_doc_links.py docs/en/README.md docs/zh/README.md
```
Expected: `--fix` rewrites un-migrated topic links to `../X.md` form (e.g. `Vector-Operations.md` → `../Vector-Operations.md`), image/README links resolve; final run exits 0. Spot-check:

```bash
grep -c "](\.\./Vector-Operations.md)" docs/en/README.md   # expect 1
```

- [ ] **Step 4: Verify old docs still link somewhere sane**

```bash
grep -rn "](README.md)" docs/*.md | head
```
Expected: no hits (topic docs do not link back to the deleted index — verified during planning). If any hit appears, rewrite it to `](en/README.md)`.

- [ ] **Step 5: Commit**

```bash
git add docs/en/README.md docs/zh/README.md
git commit -m "docs: add English/Chinese documentation indexes, drop mixed index

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 7: Batch-0 acceptance

**Files:** none new — verification only, plus any fixes it surfaces.

- [ ] **Step 1: Tool self-tests**

```bash
python scripts/split_bilingual_docs.py --self-test
python scripts/check_doc_links.py --self-test
```
Expected: `14/14 passed` and `self-test failures: 0`.

- [ ] **Step 2: Language purity of the new files**

```bash
grep -rn "TODO-i18n" README.md README.zh-CN.md docs/en docs/zh
grep -n '[一-鿿]' README.md
```
Expected: first grep empty; second grep shows only string-literal lines (review each — spec exempts Chinese string literals only).

- [ ] **Step 3: Stale content**

```bash
grep -rn 'HpcGraphExecutor\|AD\.tryHpcExecute\|HpcAutodiff\|Java 21\|column-major\|列主序\|Statsistics\|Extentions\|DML/README' README.md README.zh-CN.md docs/en docs/zh
```
Expected: no output.

- [ ] **Step 4: Link check (whole new surface)**

```bash
python scripts/check_doc_links.py
```
Expected: `0 unresolved`, exit 0.

- [ ] **Step 5: Doc example compile harness**

```bash
mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q
```
Expected: BUILD SUCCESS (extractor 5, compiler 3, integration pass).

- [ ] **Step 6: Structure assertions**

```bash
test -f docs/en/README.md && test -f docs/zh/README.md && test ! -f docs/README.md && echo STRUCTURE_OK
ls docs/*.md | wc -l    # 23 legacy topic docs remain (24 minus deleted index) — expected until their batches
```
Expected: `STRUCTURE_OK`; `23`.

- [ ] **Step 7: Commit any acceptance fixes**

```bash
git add -A -- README.md README.zh-CN.md docs/en docs/zh scripts src/test/java/com/yishape/lab/docs
git status
git commit -m "docs(batch0): acceptance fixes for bilingual scaffold

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```
(Only if Steps 1–6 surfaced changes; otherwise no commit. Never add unrelated pre-existing working-tree modifications — the `--` pathspec keeps them out.)

---

## After batch 0

Batches 1–8 follow the spec's per-batch pipeline (run split script → quality-pass en → cross-check zh → `check_doc_links.py --fix` over the whole new surface → `DocExampleCompileTest` → delete legacy file → commit). Each batch gets its own plan written when its turn arrives; the `--fix` link normalizer is what flips index/README links from `../X.md` to `X.md` as files migrate.
