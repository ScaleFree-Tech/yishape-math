# Batch 1 (Core Types) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Each task must be dispatched with its own text PLUS the Playbook sections it references (A/B/C) pasted inline — subagents never read this file.

**Goal:** Migrate batch-1 core-type docs (Vector, Matrix, Math-Utilities, Complex, Sparse + 3 example docs) from mixed bilingual `docs/*.md` into the `docs/en/` + `docs/zh/` mirror trees with quality passes, deleting each legacy file in the same commit that lands its bilingual pair.

**Architecture:** Per the approved design `docs/superpowers/specs/2026-10-04-bilingual-docs-split-design.md` (§1 structure, §2 template, §4 batch table, §6 acceptance). Batch-0 scaffold (tools + indexes) is done and green. Each doc: `split_bilingual_docs.py` draft → quality-pass EN (authority) → proofread ZH from EN → template/parity/purity/link/compile gates → `git rm` legacy → commit. One commit per source doc.

**Tech Stack:** Python 3 stdlib scripts (`scripts/`), JUnit 5 doc-example compile harness (`src/test/java/com/yishape/lab/docs/`), Maven, git-bash on Windows.

---

## Context you need (read before any task)

### Batch-0 tooling inventory (all green at plan time)

| Tool | Command | Current green value |
|------|---------|---------------------|
| Splitter | `python scripts/split_bilingual_docs.py INPUT.md --en-out EN.md --zh-out ZH.md` | `--self-test` → `61/61 passed` |
| Link checker | `python scripts/check_doc_links.py [--fix]` | `--self-test` → `self-test failures: 0` (26 PASS); surface run → `scanned 4 file(s): 0 fixed, 0 unresolved` |
| Parity | `python scripts/split_bilingual_docs.py --parity A B` (files or dirs) | exit 0/1/2; fences + `](target)` counts |
| Fence rule | `scripts/doc_fences.py` (imported by the two tools; mirrored in `DocSnippetExtractor.scanFences`) | canonical: any-indent ```/~~~ ≥3, close run ≥ open |
| Han purity | `python scripts/han_purity_scan.py PATH...` | `--self-test` 10 cases |
| ZH fence comments | `python scripts/zh_fence_comment_scan.py PATH...` | `--self-test` 12 cases |
| Compile harness | `mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q` | `Tests run: 31` BUILD SUCCESS |

Split report lands at `target/doc-split-report/<en-out-name>.report.md` and lists every `TODO-i18n` marker plus a parity verdict. Split is deterministic and overwrites its outputs.

### The five TODO-i18n marker shapes (every one must be resolved in quality pass)

1. `> **TODO-i18n:** … original below:` blockquote (missing counterpart paragraph / list-tail / description)
2. inline `**TODO-i18n:** …` prefix inside list items
3. code-comment rewrite: `// TODO-i18n: …`, `# TODO-i18n: …`, `/** TODO-i18n: … */` → replace comment body with the translation
4. `<!-- TODO-i18n: translate this table -->` before unsplit tables
5. `## [TODO-i18n] …` heading rewrite for untranslated titles

### Deferred-register dispositions (decided for batch 1)

1. **Template check → scripted** in Task 0 (`scripts/check_doc_template.py`), implementing design §6「模板检查可脚本化」.
2. **Stale-content grep → NOT scripted**; it is one stable command, run as a checklist gate (Playbook C).
3. **Unspaced `中文/English` pair pin → waived** (documented limitation; such pairs fall to TODO-i18n and are handled by the quality pass).
4. **N7 (parity counts links inside fences)** → Playbook A rule 6: code comments must never change the count of `](target)` shapes; PARITY_OK is a hard gate, never pad.
5. **`stripComments` text-block edges (A: claim shapes in string literals claim; B: odd unescaped `"` in `"""` desyncs comment blanking)** → watch only. If `DocExampleCompileTest` or the claim guard misbehaves on a real doc fixture, note it in the task report; do NOT redesign `stripComments` in batch 1.

### Playbook A — quality-pass rules (applies to every migrated file)

1. **EN is the authority.** Fix structure/content in the EN version first; then proofread the ZH version **against the finished EN version** (not merely against the split draft). ZH must read as native Chinese prose — no leftover English paragraphs (design §6 语言纯度), no translationese where avoidable.
2. **Resolve every TODO-i18n marker** (all five shapes above). End state of `grep -rn "TODO-i18n" docs/en docs/zh` is empty.
3. **Template** (design §2). Split enforcement into two tiers — `check_doc_template.py` only gates the four scripted elements; everything else is quality-pass + review responsibility and the script will NOT catch its absence:
   - **Scripted** (checker green required): switcher line in the correct language form, `## Table of Contents` / `## 目录`, `## Quick Start` / `## 快速上手`, `## See Also` / `## 相关文档`.
   - **Quality-pass owned** (judgment; reviewers verify): single-language H1; switcher line **directly under H1** (`**English** | [简体中文](../zh/<same-name>)` in EN, mirrored in ZH; examples use `../../zh/examples/<same-name>`); one-line positioning sentence naming the facade (`Linalg`, `Stats`, …); Quick Start body is a **complete runnable class** (imports + `public class` + `main`); free-form core sections; `## Examples` / `## 示例` section present (topic docs link to `examples/<Name>-Examples.md`; example docs link back to their topic guide); `## See Also` / `## 相关文档` links meaningful up/downstream docs. For example docs Quick Start = the smallest complete example in the file.
4. **Code comments follow file language**: EN files English comments, ZH files Chinese comments. Code identifiers, API names, math symbols, string literals stay untranslated.
5. **Stale content** must not survive (Playbook C grep). Also fix in-pass: broken links found by the reports/`check_doc_links.py`, wrong years, competitor-library names, `Java 21`→`Java 25`, etc.
6. **N7 watch**: comment translation must keep the fence-internal `](target)` shapes identical between trees (they are code, not prose). If a pair fails `--parity`, diff the link shapes; fix real asymmetry, never pad.
7. **Compile errors are alarms**: `DocExampleCompileTest` failures are API-drift clues. Per CLAUDE.md §7f three-phase: find root cause, fix the **documentation example**, never the library code. Small n<100 loop rules etc. do not apply to docs. **The compile harness only compiles complete classes — fragment fences are API-checked by hand**: before the gate step, verify EVERY snippet (fragment or complete) against the real API signatures (read the interface/impl, e.g. `IVector.java`), and recompute every numeric claim in comments (`// mean: 8.0` style). Non-compiling fragments, wrong return-type assumptions (e.g. `dot` returns `IVector` not scalar — scalar is `dotValue()`), and wrong annotated outputs are review blockers.

### Playbook B — per-doc pipeline commands (parameterize `<Name>`)

```bash
# 1. split (deterministic; overwrites drafts)
python scripts/split_bilingual_docs.py docs/<Name>.md --en-out docs/en/<Name>.md --zh-out docs/zh/<Name>.md
# examples variant: docs/examples/<Name>.md -> docs/en/examples/<Name>.md, docs/zh/examples/<Name>.md

# 2. quality-pass both trees per Playbook A (reports at target/doc-split-report/<Name>.report.md)

# 3. template check
python scripts/check_doc_template.py docs/en/<Name>.md docs/zh/<Name>.md

# 4. parity (hard gate)
python scripts/split_bilingual_docs.py --parity docs/en/<Name>.md docs/zh/<Name>.md

# 5. purity
python scripts/han_purity_scan.py docs/en/<Name>.md
python scripts/zh_fence_comment_scan.py docs/zh/<Name>.md

# 6. no markers left
grep -rn "TODO-i18n" docs/en/<Name>.md docs/zh/<Name>.md   # expect empty

# 7. links: normalize (flips ../X.md -> X.md as partners migrate) then verify
python scripts/check_doc_links.py --fix
python scripts/check_doc_links.py                          # 0 unresolved, exit 0

# 8. compile harness (fix DOC on failure, per Playbook A rule 7)
mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q

# 8b. book/ link flip (controller ruling 2026-10-05: design "out of scope" covers book
#     CONTENT, not dangling links caused by our deletions). Find book sites pointing at
#     this batch's deleted legacy paths and flip targets to docs/zh/... (link text only):
grep -rn 'docs/<Name>\.md\|docs/examples/<Name>\.md' book/   # flip each hit to ../docs/zh/<path> at the right depth

# 9. commit (one commit per source doc; add pathspec is safe: docs/en|zh are batch-owned trees)
git rm -- docs/<Name>.md                                    # examples: docs/examples/<Name>.md
git add -- README.md README.zh-CN.md docs/en docs/zh
git commit -m "docs(batch1): migrate <Name> to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Playbook C — stale-content grep (must be empty on migrated files)

```bash
grep -rn 'HpcGraphExecutor\|AD\.tryHpcExecute\|HpcAutodiff\|Java 21\|column-major\|列主序\|MCLP/README.md\|MCQP/README.md\|DML/README.md' docs/en docs/zh
```

### File structure (batch 1)

| Source (delete at its commit) | Create | Size |
|-------------------------------|--------|------|
| `docs/Vector-Operations.md` | `docs/en/Vector-Operations.md`, `docs/zh/Vector-Operations.md` | 715 |
| `docs/examples/Vector-Examples.md` | `docs/en/examples/Vector-Examples.md`, `docs/zh/examples/Vector-Examples.md` | 802 |
| `docs/Matrix-Operations.md` | `docs/en/Matrix-Operations.md`, `docs/zh/Matrix-Operations.md` | 765 |
| `docs/examples/Matrix-Examples.md` | `docs/en/examples/Matrix-Examples.md`, `docs/zh/examples/Matrix-Examples.md` | 1014 |
| `docs/Math-Utilities.md` | `docs/en/Math-Utilities.md`, `docs/zh/Math-Utilities.md` | 370 |
| `docs/examples/Math-Utilities-Examples.md` | `docs/en/examples/Math-Utilities-Examples.md`, `docs/zh/examples/Math-Utilities-Examples.md` | 596 |
| `docs/Complex-Operations.md` | `docs/en/Complex-Operations.md`, `docs/zh/Complex-Operations.md` | 166 |
| `docs/Sparse-Operations.md` | `docs/en/Sparse-Operations.md`, `docs/zh/Sparse-Operations.md` | 342 |

Images (if any) stay at `docs/images/` and are referenced `../images/…` from topic docs, `../../images/…` from example docs. Intra-batch See Also / example links flip to in-tree form via `--fix` as partners land; links to not-yet-migrated docs (e.g. `../Statistics-Operations.md`) legitimately keep pointing at legacy files until their batch.

---

### Task 0: Template checker + pre-flight

**Files:**
- Create: `scripts/check_doc_template.py`
- Touch: none else

- [ ] **Step 1: Pre-flight — confirm batch-0 harness still green**

```bash
python scripts/split_bilingual_docs.py --self-test          # 61/61 passed
python scripts/check_doc_links.py --self-test               # self-test failures: 0
python scripts/han_purity_scan.py --self-test               # failures: 0
python scripts/zh_fence_comment_scan.py --self-test         # failures: 0
mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q   # Tests run: 31
```
Any deviation → STOP and report (do not "fix" pre-existing drift silently).

- [ ] **Step 2: Write the failing self-test, run it to see it fail**

Create `scripts/check_doc_template.py` with `--self-test` first (the module may not run yet — seeing it fail is the point). Self-test cases (run against fixtures in a temp `target/doc-tmpl/{en,zh}/`-style layout so path-based language inference works):
1. complete EN file → 0 problems
2. complete ZH file → 0 problems
3. EN file missing `## Table of Contents` → 1 finding naming it
4. EN file with the ZH switcher line → switcher finding
5. EN file with Chinese headings (`## 目录` etc.) → 3 findings
6. ZH file missing `## 相关文档` → 1 finding
7. `main([])` → exit 2 (usage)

- [ ] **Step 3: Implement (complete code below)**

```python
#!/usr/bin/env python3
"""Check the unified doc template (design §2) on bilingual tree docs.

Required per file (§6 结构完整): language switcher line, Table of Contents,
Quick Start, See Also. Language comes from the path: any `zh` path segment
means Chinese headings, else English. Exit 0 = all pass, 1 = findings,
2 = usage error. House style matches scripts/check_doc_links.py.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SWITCHER = {
    "en": re.compile(r"^\*\*English\*\*\s*\|\s*\[简体中文\]\([^)]+\)\s*$", re.M),
    "zh": re.compile(r"^\[English\]\([^)]+\)\s*\|\s*\*\*简体中文\*\*\s*$", re.M),
}
HEADINGS = {
    "en": [
        ("Table of Contents", re.compile(r"^##\s+Table of Contents\s*$", re.M)),
        ("Quick Start", re.compile(r"^##\s+Quick Start\s*$", re.M)),
        ("See Also", re.compile(r"^##\s+See Also\s*$", re.M)),
    ],
    "zh": [
        ("目录", re.compile(r"^##\s+目录\s*$", re.M)),
        ("快速上手", re.compile(r"^##\s+快速上手\s*$", re.M)),
        ("相关文档", re.compile(r"^##\s+相关文档\s*$", re.M)),
    ],
}


def lang_of(path: Path) -> str:
    return "zh" if "zh" in path.as_posix().split("/") else "en"


def check_file(path: Path) -> list[str]:
    src = path.read_text(encoding="utf-8")
    lang = lang_of(path)
    problems = []
    if not SWITCHER[lang].search(src):
        problems.append(f"{path}: missing or wrong-language switcher line")
    for name, pat in HEADINGS[lang]:
        if not pat.search(src):
            problems.append(f"{path}: missing '## {name}'")
    return problems


def iter_md(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            out.extend(sorted(p.rglob("*.md")))
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(raw)
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*", help="markdown files or directories")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.paths:
        print("usage: check_doc_template.py PATH [PATH ...]", file=sys.stderr)
        return 2
    try:
        files = iter_md(args.paths)
    except FileNotFoundError as e:
        print(f"error: not found: {e.args[0]}", file=sys.stderr)
        return 2
    problems: list[str] = []
    for f in files:
        problems.extend(check_file(f))
    for line in problems:
        print(line)
    print(f"checked {len(files)} markdown file(s): {len(problems)} problem(s)")
    return 1 if problems else 0


def self_test() -> int:
    import tempfile

    en_ok = (
        "# Vector Operations\n\n"
        "**English** | [简体中文](../zh/Vector-Operations.md)\n\n"
        "One-line positioning.\n\n"
        "## Table of Contents\n\n- [Quick Start](#quick-start)\n\n"
        "## Quick Start\n\n```java\npublic class T { public static void main(String[] a) {} }\n```\n\n"
        "## See Also\n\n- [Matrix](Matrix-Operations.md)\n"
    )
    zh_ok = (
        "# 向量运算\n\n"
        "[English](../en/Vector-Operations.md) | **简体中文**\n\n"
        "一句话定位。\n\n"
        "## 目录\n\n- [快速上手](#快速上手)\n\n"
        "## 快速上手\n\n```java\npublic class T { public static void main(String[] a) {} }\n```\n\n"
        "## 相关文档\n\n- [矩阵](Matrix-Operations.md)\n"
    )
    cases = [
        ("en complete passes", en_ok, "en", 0),
        ("zh complete passes", zh_ok, "zh", 0),
        ("en missing TOC is a finding", en_ok.replace("## Table of Contents\n\n- [Quick Start](#quick-start)\n\n", ""), "en", 1),
        ("en with zh switcher is a finding", en_ok.replace(
            "**English** | [简体中文](../zh/Vector-Operations.md)",
            "[English](../en/Vector-Operations.md) | **简体中文**"), "en", 1),
        ("en with zh headings is 3 findings", en_ok.replace("Table of Contents", "目录")
            .replace("Quick Start", "快速上手").replace("See Also", "相关文档"), "en", 3),
        ("zh missing See Also is a finding", zh_ok.replace("## 相关文档\n\n- [矩阵](Matrix-Operations.md)\n", ""), "zh", 1),
    ]
    failures = 0
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for i, (name, body, lang, want) in enumerate(cases):
            f = root / lang / f"case{i}.md"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(body, encoding="utf-8")
            got = len(check_file(f))
            ok = got == want
            print(f"{'PASS' if ok else 'FAIL'}  {name} (want {want}, got {got})")
            if not ok:
                failures += 1
    if main([]) != 2:
        print("FAIL  usage error must exit 2")
        failures += 1
    else:
        print("PASS  usage error exits 2")
    total = len(cases) + 1
    print(f"{total - failures}/{total} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
```

- [ ] **Step 4: Run self-test to green**

```bash
python scripts/check_doc_template.py --self-test
```
Expected: `7/7 passed`, exit 0.

- [ ] **Step 5: Smoke on batch-0 indexes (they are NOT template docs — expect findings, ignore)**

```bash
python scripts/check_doc_template.py docs/en/README.md docs/zh/README.md
```
Expected: exit 1 with missing-heading findings (indexes have their own layout). This is the documented scope boundary: the checker is for migrated topic/example docs only.

- [ ] **Step 6: Commit**

```bash
git add -- scripts/check_doc_template.py
git status    # staged = exactly this file
git commit -m "feat(docs): template structure checker for bilingual doc batches

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 1: Vector-Operations + Vector-Examples

**Files:**
- Split inputs: `docs/Vector-Operations.md`, `docs/examples/Vector-Examples.md`
- Create: `docs/en/Vector-Operations.md`, `docs/zh/Vector-Operations.md`, `docs/en/examples/Vector-Examples.md`, `docs/zh/examples/Vector-Examples.md`
- May touch (link flips via `--fix`): `README.md`, `README.zh-CN.md`, `docs/en/README.md`, `docs/zh/README.md`
- Delete (in this task's commits): the two split inputs

- [ ] **Step 1: Split both sources** (Playbook B step 1 for `Vector-Operations` and for `examples/Vector-Examples`)
- [ ] **Step 2: Read both split reports** (`target/doc-split-report/Vector-Operations.report.md`, `target/doc-split-report/Vector-Examples.report.md`) — enumerate every TODO-i18n marker and every 无法拆分 block; all must be handled in Steps 3–4.
- [ ] **Step 3: Quality-pass EN versions** (Playbook A). Vector-Examples EN: `../images/…` → `../../images/…` if the draft kept a wrong relative depth; Quick Start = smallest complete example; Examples section links back to `../Vector-Operations.md`.
- [ ] **Step 4: Quality-pass ZH versions against the finished EN** (Playbook A rule 1).
- [ ] **Step 5: Gates** — Playbook B steps 3–8 for both pairs (`check_doc_template`, `--parity` ×2, purity ×2 pairs, `grep TODO-i18n` empty, `check_doc_links.py --fix` then green, mvn harness). Report the publishEntry line (fragments/complete counts) from DocExampleCompileTest.
- [ ] **Step 6: Commit (two commits, topic first)**

```bash
git rm -- docs/Vector-Operations.md
git add -- README.md README.zh-CN.md docs/en docs/zh
git commit -m "docs(batch1): migrate Vector-Operations to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"

git rm -- docs/examples/Vector-Examples.md
git add -- README.md README.zh-CN.md docs/en docs/zh
git commit -m "docs(batch1): migrate Vector-Examples to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 2: Matrix-Operations + Matrix-Examples

**Files:**
- Split inputs: `docs/Matrix-Operations.md`, `docs/examples/Matrix-Examples.md`
- Create: `docs/en|zh/Matrix-Operations.md`, `docs/en|zh/examples/Matrix-Examples.md`
- May touch (link flips): `README.md`, `README.zh-CN.md`, `docs/en/README.md`, `docs/zh/README.md`, `docs/en|zh/Vector-Operations.md`, `docs/en|zh/examples/Vector-Examples.md`
- Delete: the two split inputs

- [ ] **Step 1: Split both sources** (Playbook B step 1 for `Matrix-Operations` and `examples/Matrix-Examples`)
- [ ] **Step 2: Read both split reports** — enumerate every marker/无法拆分 block.
- [ ] **Step 3: Quality-pass EN versions.** Note: the `.npy` quick references at the top of Matrix-Examples must survive migration intact (the index README points readers there). Preserve the `Linalg`/`IMatrix` API naming exactly.
- [ ] **Step 4: Quality-pass ZH versions against the finished EN.**
- [ ] **Step 5: Gates** — Playbook B steps 3–8 for both pairs. N7 watch: Matrix-Examples is the largest file with many code blocks — parity failures there will most likely be fence-internal link-shape drift from comment translation; fix by keeping code identical across trees.
- [ ] **Step 6: Commit (two commits, topic first)**

```bash
git rm -- docs/Matrix-Operations.md
git add -- README.md README.zh-CN.md docs/en docs/zh
git commit -m "docs(batch1): migrate Matrix-Operations to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"

git rm -- docs/examples/Matrix-Examples.md
git add -- README.md README.zh-CN.md docs/en docs/zh
git commit -m "docs(batch1): migrate Matrix-Examples to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 3: Math-Utilities + Math-Utilities-Examples

**Files:**
- Split inputs: `docs/Math-Utilities.md`, `docs/examples/Math-Utilities-Examples.md`
- Create: `docs/en|zh/Math-Utilities.md`, `docs/en|zh/examples/Math-Utilities-Examples.md`
- May touch (link flips): `README.md`, `README.zh-CN.md`, `docs/en/README.md`, `docs/zh/README.md`, the Task-1/2 migrated files
- Delete: the two split inputs

- [ ] **Step 1: Split both sources** (Playbook B step 1 for `Math-Utilities` and `examples/Math-Utilities-Examples`)
- [ ] **Step 2: Read both split reports** — enumerate every marker/无法拆分 block.
- [ ] **Step 3: Quality-pass EN versions.** `RereMathUtil` API naming preserved; Quick Start is a complete runnable class.
- [ ] **Step 4: Quality-pass ZH versions against the finished EN.**
- [ ] **Step 5: Gates** — Playbook B steps 3–8 for both pairs.
- [ ] **Step 6: Commit (two commits, topic first)**

```bash
git rm -- docs/Math-Utilities.md
git add -- README.md README.zh-CN.md docs/en docs/zh
git commit -m "docs(batch1): migrate Math-Utilities to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"

git rm -- docs/examples/Math-Utilities-Examples.md
git add -- README.md README.zh-CN.md docs/en docs/zh
git commit -m "docs(batch1): migrate Math-Utilities-Examples to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 4: Complex-Operations + Sparse-Operations

**Files:**
- Split inputs: `docs/Complex-Operations.md`, `docs/Sparse-Operations.md` (no example docs exist for these — design §4)
- Create: `docs/en|zh/Complex-Operations.md`, `docs/en|zh/Sparse-Operations.md`
- May touch (link flips): `README.md`, `README.zh-CN.md`, `docs/en/README.md`, `docs/zh/README.md`, the Task-1–3 migrated files
- Delete: the two split inputs

- [ ] **Step 1: Split both sources** (Playbook B step 1 for `Complex-Operations` and `Sparse-Operations`)
- [ ] **Step 2: Read both split reports** — enumerate every marker/无法拆分 block.
- [ ] **Step 3: Quality-pass EN versions.** The Examples section of these two topic docs embeds excerpts (no separate example doc) — keep it self-sufficient.
- [ ] **Step 4: Quality-pass ZH versions against the finished EN.**
- [ ] **Step 5: Gates** — Playbook B steps 3–8 for both pairs.
- [ ] **Step 6: Commit (two commits)**

```bash
git rm -- docs/Complex-Operations.md
git add -- README.md README.zh-CN.md docs/en docs/zh
git commit -m "docs(batch1): migrate Complex-Operations to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"

git rm -- docs/Sparse-Operations.md
git add -- README.md README.zh-CN.md docs/en docs/zh
git commit -m "docs(batch1): migrate Sparse-Operations to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 5: Batch-1 acceptance

**Files:** none new — verification only, plus any fixes it surfaces (commit only if changes appear).

- [ ] **Step 1: Structure & deletion gates**

```bash
ls docs/*.md | wc -l          # 23 - 5 = 18
ls docs/examples/*.md | wc -l # 14 - 3 = 11
diff <(cd docs/en && find . -name '*.md' | sort) <(cd docs/zh && find . -name '*.md' | sort)   # empty
test ! -f docs/Vector-Operations.md && test ! -f docs/Matrix-Operations.md && test ! -f docs/Math-Utilities.md && test ! -f docs/Complex-Operations.md && test ! -f docs/Sparse-Operations.md && test ! -f docs/examples/Vector-Examples.md && test ! -f docs/examples/Matrix-Examples.md && test ! -f docs/examples/Math-Utilities-Examples.md && echo LEGACY_GONE
```
Expected: `18`, `11`, empty diff, `LEGACY_GONE`.

- [ ] **Step 2: Template + markers + purity + stale**

```bash
# 16 migrated files exactly (index READMEs are exempt — they use their own layout)
find docs/en docs/zh -name '*.md' ! -name 'README.md' | sort | xargs python scripts/check_doc_template.py
# expected: checked 16 markdown file(s): 0 problem(s), exit 0
grep -rn "TODO-i18n" docs/en docs/zh                            # empty
python scripts/han_purity_scan.py docs/en                       # only switcher + string-literal Han
python scripts/zh_fence_comment_scan.py docs/zh                 # only known false-positive classes
grep -rn 'HpcGraphExecutor\|AD\.tryHpcExecute\|HpcAutodiff\|Java 21\|column-major\|列主序\|MCLP/README.md\|MCQP/README.md\|DML/README.md' docs/en docs/zh   # empty
```

- [ ] **Step 3: Parity all 8 pairs**

```bash
python scripts/split_bilingual_docs.py --parity docs/en/Vector-Operations.md docs/zh/Vector-Operations.md
python scripts/split_bilingual_docs.py --parity docs/en/examples/Vector-Examples.md docs/zh/examples/Vector-Examples.md
python scripts/split_bilingual_docs.py --parity docs/en/Matrix-Operations.md docs/zh/Matrix-Operations.md
python scripts/split_bilingual_docs.py --parity docs/en/examples/Matrix-Examples.md docs/zh/examples/Matrix-Examples.md
python scripts/split_bilingual_docs.py --parity docs/en/Math-Utilities.md docs/zh/Math-Utilities.md
python scripts/split_bilingual_docs.py --parity docs/en/examples/Math-Utilities-Examples.md docs/zh/examples/Math-Utilities-Examples.md
python scripts/split_bilingual_docs.py --parity docs/en/Complex-Operations.md docs/zh/Complex-Operations.md
python scripts/split_bilingual_docs.py --parity docs/en/Sparse-Operations.md docs/zh/Sparse-Operations.md
```
Expected: 8× `PARITY_OK`, exit 0 each.

- [ ] **Step 4: Links + index flips**

```bash
python scripts/check_doc_links.py --fix
python scripts/check_doc_links.py    # expect scanned 20 file(s): 0 fixed, 0 unresolved (2 roots + 9 en + 9 zh)
grep -n '\.\./Vector-Operations\.md\|\.\./Matrix-Operations\.md\|\.\./Math-Utilities\.md\|\.\./Complex-Operations\.md\|\.\./Sparse-Operations\.md\|\.\./examples/Vector-Examples\.md\|\.\./examples/Matrix-Examples\.md\|\.\./examples/Math-Utilities-Examples\.md' README.md README.zh-CN.md docs/en/README.md docs/zh/README.md   # empty — all flipped in-tree
```

- [ ] **Step 5: Compile harness**

```bash
mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q
```
Expected: BUILD SUCCESS (report totals — will exceed 31 as the examples docs contribute complete examples). Fix doc examples on failure (Playbook A rule 7).

- [ ] **Step 6: Tool self-tests still green**

```bash
python scripts/split_bilingual_docs.py --self-test    # 61/61
python scripts/check_doc_links.py --self-test         # failures: 0
python scripts/check_doc_template.py --self-test      # 7/7
```

- [ ] **Step 7: Commit any acceptance fixes (only if steps 1–6 surfaced changes)**

```bash
git add -- README.md README.zh-CN.md docs/en docs/zh scripts src/test/java/com/yishape/lab/docs
git status   # staged must be only acceptance fixes — anything unexpected = STOP and report
git commit -m "docs(batch1): acceptance fixes for core types

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## After batch 1

Batches 2–8 per design §4 (Data/Stats → ML/DML → Optimization → Autodiff/op_schema → Signals/TimeSeries/Audio → Visualization/plot-gallery → Platform docs + global final check). Each batch gets its own plan; carry the deferred register (now in controller memory) and any batch-1 lessons forward. Final acceptance after batch 8 (design §6): `docs/` contains only `en/`, `zh/`, `images/`; tree structures identical; root README cross-links correct.
