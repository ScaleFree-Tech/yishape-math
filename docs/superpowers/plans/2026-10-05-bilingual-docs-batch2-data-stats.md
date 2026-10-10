# Batch 2 (Data & Statistics) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Each task must be dispatched with its own text PLUS the Playbook sections it references (A/B/C) pasted inline — subagents never read this file.

**Goal:** Migrate batch-2 data/stats docs (DataFrame-Operations, Statistics-Operations + their two example docs) from mixed bilingual `docs/*.md` into the `docs/en/` + `docs/zh/` mirror trees with quality passes, deleting each legacy file in the same commit that lands its bilingual pair; plus one carry-forward index-polish commit; then batch acceptance.

**Architecture:** Same pipeline as approved batch-1 (`docs/superpowers/plans/2026-10-05-bilingual-docs-batch1-core-types.md`, fully executed and capstone-approved): split → quality-pass EN (authority) → proofread ZH from finished EN → gates → legacy `git rm` in the same commit → one commit per source doc. Batch-1 lessons (commit atomicity, fragment hand-checks, surefire publishEntry limitation) are baked into the Playbooks below.

**Tech Stack:** Python 3 stdlib scripts (`scripts/`, shipped in batch 0/1), JUnit 5 doc-example compile harness (`src/test/java/com/yishape/lab/docs/`), Maven, git-bash on Windows.

---

## Context you need (read before any task)

### Tooling inventory (green at plan time; batch-1 acceptance values)

| Tool | Command | Green value |
|------|---------|-------------|
| Splitter | `python scripts/split_bilingual_docs.py INPUT.md --en-out EN.md --zh-out ZH.md` | `--self-test` → `61/61 passed` |
| Link checker | `python scripts/check_doc_links.py [--fix]` | `--self-test` → `self-test failures: 0`; surface run → `scanned 20 file(s): 0 fixed, 0 unresolved` (grows to 28 this batch: 2 roots + 13 en + 13 zh) |
| Template checker | `python scripts/check_doc_template.py PATH...` | `--self-test` → `7/7 passed` |
| Parity | `python scripts/split_bilingual_docs.py --parity A B` | exit 0; fences + `](target)` counts |
| Han purity | `python scripts/han_purity_scan.py PATH...` | `--self-test` 10 cases |
| ZH fence comments | `python scripts/zh_fence_comment_scan.py PATH...` | `--self-test` 12 cases |
| Compile harness | `mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q` | `Tests run: 31` BUILD SUCCESS (31 is structural — JUnit method count; report the `publishEntry` line separately) |

Split report lands at `target/doc-split-report/<en-out-name>.report.md`. Split is deterministic and **overwrites its outputs — never re-run the splitter after the quality pass**.

**Surefire limitation (batch-1 lesson):** surefire does NOT surface `TestReporter.publishEntry` in console/XML/TXT output. To report snippet counts, run `DocSnippetExtractor.scanFile` in a scratch class OUTSIDE the repo (`C:/Users/lteb2/AppData/Local/Temp/...` or `/tmp/...`) — never inside the repo.

### The five TODO-i18n marker shapes (every one must be resolved in quality pass)

1. `> **TODO-i18n:** … original below:` blockquote (missing counterpart paragraph / list-tail / description)
2. inline `**TODO-i18n:** …` prefix inside list items
3. code-comment rewrite: `// TODO-i18n: …`, `# TODO-i18n: …`, `/** TODO-i18n: … */` → replace comment body with the translation
4. `<!-- TODO-i18n: translate this table -->` before unsplit tables
5. `## [TODO-i18n] …` heading rewrite for untranslated titles

### Deferred-register dispositions for this batch

- **Register item 13 (Complex/Sparse missing from learning paths + root Core Classes) → DONE IN THIS BATCH** as Task 4 (one dedicated commit).
- Stale-content grep stays a checklist gate (Playbook C), not scripted — same as batch 1.
- Unspaced `中文/English` pair pin — waived (falls to TODO-i18n, handled by quality pass).
- Parity counts links inside fences (intentional) — N7 watch, never pad.
- `stripComments` text-block edges — watch only; if the compile harness misbehaves on a real fixture, note it in the task report; do NOT redesign it.
- Register items 6 (plot-gallery quality) and 10–12 (src/ observations) — NOT this batch (6 → batch 7; 10–12 → dedicated src commits).
- batch-1 cosmetic drift (See Also backtick style, positioning-line phrasing, ZH title verbs) — do NOT retrofit batch-1 files; this batch just applies its OWN consistent style. Styles converge opportunistically when a file is already touched for a link flip.

### Playbook A — quality-pass rules (applies to every migrated file)

1. **EN is the authority.** Fix structure/content in the EN version first; then proofread the ZH version **against the finished EN version** (not merely against the split draft). ZH must read as native Chinese prose — no leftover English paragraphs (design §6 语言纯度), no translationese where avoidable.
2. **Resolve every TODO-i18n marker** (all five shapes above). End state of `grep -rn "TODO-i18n" docs/en docs/zh` (scoped to the task's files) is empty.
3. **Template** (design §2), two tiers:
   - **Scripted** (checker green required): switcher line in the correct language form, `## Table of Contents` / `## 目录`, `## Quick Start` / `## 快速上手`, `## See Also` / `## 相关文档`.
   - **Quality-pass owned** (judgment; reviewers verify): single-language H1; switcher line **directly under H1** (`**English** | [简体中文](../zh/<same-name>)` in EN, mirrored in ZH; examples use `../../zh/examples/<same-name>`); one-line positioning sentence naming the facade (`DataFrame`, `Stats`, …); Quick Start body is a **complete runnable class** (imports + `public class` + `main`); free-form core sections; `## Examples` / `## 示例` section present (topic docs link to `examples/<Name>-Examples.md`; example docs link back to their topic guide); `## See Also` / `## 相关文档` links meaningful up/downstream docs. For example docs Quick Start = the smallest complete example in the file.
4. **Code comments follow file language**: EN files English comments, ZH files Chinese comments. Code identifiers, API names, math symbols, string literals stay untranslated.
5. **Stale content** must not survive (Playbook C grep). Also fix in-pass: broken links found by the reports/`check_doc_links.py`, wrong years, competitor-library names, `Java 21`→`Java 25`, etc.
6. **N7 watch**: comment translation must keep the fence-internal `](target)` shapes identical between trees (they are code, not prose). If a pair fails `--parity`, diff the link shapes; fix real asymmetry, never pad.
7. **Compile errors are alarms**: `DocExampleCompileTest` failures are API-drift clues. Per CLAUDE.md §7f three-phase: find root cause, fix the **documentation example**, never the library code. **The compile harness only compiles complete classes — fragment fences are API-checked by hand**: before the gate step, verify EVERY snippet (fragment or complete) against the real API signatures (read the facade/impl sources), and recompute every numeric claim in comments (`// ≈0.975` style — use `≈` for float results). Non-compiling fragments, wrong return-type assumptions, and wrong annotated outputs are review blockers. When in doubt, wrap the snippet in a real class and `javac -cp target/classes` it in a scratch dir OUTSIDE the repo.
8. **ZH purity manual sweep (the automated scans MISS these classes)**: bilingual string literals (e.g. `"前几行 / First few rows"` left in a ZH file), English prose comments inside ZH fences, whole leftover English paragraphs in ZH prose. Sweep both files by hand before gates.

### Playbook B — per-doc pipeline commands (parameterize `<Name>`)

**Process ONE doc fully (split → quality pass → gates → commit) before starting the next. Serial execution is a commit-atomicity requirement — a batch run of both pairs' splits caused a cross-commit pair split in batch 1 (fixed by history rewrite).**

```bash
# 1. split (deterministic; overwrites drafts — NEVER re-run after the quality pass)
python scripts/split_bilingual_docs.py docs/<Name>.md --en-out docs/en/<Name>.md --zh-out docs/zh/<Name>.md
# examples variant: docs/examples/<Name>.md -> docs/en/examples/<Name>.md, docs/zh/examples/<Name>.md

# 2. quality-pass both trees per Playbook A (report at target/doc-split-report/<Name>.report.md;
#    read it first — enumerate every marker and 无法拆分 block)

# 3. template check
python scripts/check_doc_template.py docs/en/<Name>.md docs/zh/<Name>.md

# 4. parity (hard gate)
python scripts/split_bilingual_docs.py --parity docs/en/<Name>.md docs/zh/<Name>.md

# 5. purity
python scripts/han_purity_scan.py docs/en/<Name>.md
python scripts/zh_fence_comment_scan.py docs/zh/<Name>.md

# 6. no markers left
grep -rn "TODO-i18n" docs/en/<Name>.md docs/zh/<Name>.md   # expect empty

# 7. links: normalize (flips ../X.md -> X.md as partners migrate; root READMEs get
#    docs/en|zh/ prefix) then verify. Links to NOT-yet-migrated legacy docs legitimately
#    keep pointing at legacy files until their batch — fine while the target exists.
python scripts/check_doc_links.py --fix
python scripts/check_doc_links.py                          # 0 unresolved, exit 0

# 8. compile harness (fix DOC on failure, per Playbook A rule 7)
mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q

# 8b. book/ link flip: design "out of scope" covers book CONTENT, not dangling links caused
#     by our deletions. (batch-2 note: book/ had ZERO hits for these 4 names at plan time —
#     re-grep anyway in case anything changed, flip hits to docs/zh/... at the right depth)
grep -rn 'docs/<Name>\.md\|docs/examples/<Name>\.md' book/

# 9. commit (one commit per source doc) — ATOMICITY CHECK first:
git add -- README.md README.zh-CN.md docs/en docs/zh
git diff --cached --name-only
#   MUST contain: D docs/<Name>.md (or D docs/examples/<Name>.md), A exactly that pair's
#   2 files, plus link flips you made (4 READMEs, in-tree indexes, previously-migrated
#   docs touched by --fix). If a NOT-yet-committed doc's files appear → STOP, unstage them
#   (`git restore --staged <path>` — safe, never touches working tree), then commit.
git commit -m "docs(batch2): migrate <Name> to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Playbook C — stale-content grep (must be empty on migrated files)

```bash
grep -rn 'HpcGraphExecutor\|AD\.tryHpcExecute\|HpcAutodiff\|Java 21\|column-major\|列主序\|MCLP/README.md\|MCQP/README.md\|DML/README.md' docs/en docs/zh
```

### File structure (batch 2)

| Source (delete at its commit) | Create | Size |
|-------------------------------|--------|------|
| `docs/DataFrame-Operations.md` | `docs/en|zh/DataFrame-Operations.md` | 552 |
| `docs/examples/DataFrame-Examples.md` | `docs/en|zh/examples/DataFrame-Examples.md` | 846 |
| `docs/Statistics-Operations.md` | `docs/en|zh/Statistics-Operations.md` | 1247 |
| `docs/examples/Statistics-Examples.md` | `docs/en|zh/examples/Statistics-Examples.md` | 1714 |

**API context (verify everything against source — do not assume):**
- `DataFrame` facade package `com.yishape.lab.math.data`: `DataFrame`, `Column`, `ColumnType` (String/Numeric), `DataFrame.readCsv(path, sep, header)`, row/column slicing, IMatrix interop. Legacy Quick Start uses `Column` fluent setters (`setName().setColumnType().setData(List)`) — verify signatures.
- `Stats` facade (`com.yishape.lab.math.stats`): `.estimator` `.tester` `.anova` sub-facades, 14 distributions (`Stats.norm(...)` etc.); distribution objects expose `pdf`/`cdf`/`sample`. Legacy Stats Quick Start also embeds GMM/EM (`GaussianMixtureModel`, `EMAlgorithm`) — verify their actual package and constructor signatures; if they are ML-side classes, the docs may legitimately reference them (check where they live) or the example may need replacing with a stats-side one.
- Return-type traps from batch 1 still apply: reductions return 1-element vectors (`*Value()` scalars); verify every assignment's target type.

**Known reference targets (existing links INTO these docs, all must end up flipped):**
- Root `README.md:747,749,765,767` and `README.zh-CN.md` same lines → `docs/en|zh/...` form (matches `docs/en/Vector-Operations.md` pattern at :745).
- `docs/en|zh/README.md`: learning-path bullets (Statistics :34/:30, DataFrame :41/:37) + Files-table rows (:59/:55, :66/:62) → in-tree form.
- Migrated See Also: `docs/en|zh/{Vector,Matrix,Math-Utilities}-Operations.md` link `../Statistics-Operations.md` → in-tree once Statistics migrates (DataFrame is not in those See Also lists).
- `book/`: 0 hits at plan time for all 4 names.

Images (if any) stay at `docs/images/`, referenced `../images/…` from topic docs, `../../images/…` from example docs. Links to not-yet-migrated docs (e.g. `../Optimization-Algorithms.md`) keep pointing at legacy files until their batch.

---

### Task 0: Pre-flight

**Files:** none

- [ ] **Step 1: Confirm the harness is still green before touching anything**

```bash
python scripts/split_bilingual_docs.py --self-test          # 61/61 passed
python scripts/check_doc_links.py --self-test               # self-test failures: 0
python scripts/check_doc_template.py --self-test            # 7/7 passed
python scripts/han_purity_scan.py --self-test               # failures: 0
python scripts/zh_fence_comment_scan.py --self-test         # failures: 0
python scripts/check_doc_links.py                           # scanned 20 file(s): 0 fixed, 0 unresolved
git status --short | wc -l                                  # ~306 pre-existing WIP files — untouched by us
```
Any deviation → STOP and report (do not "fix" pre-existing drift silently). No commit (Task 0 creates nothing).

---

### Task 1: DataFrame-Operations + DataFrame-Examples

**Files:**
- Split inputs: `docs/DataFrame-Operations.md`, `docs/examples/DataFrame-Examples.md`
- Create: `docs/en|zh/DataFrame-Operations.md`, `docs/en|zh/examples/DataFrame-Examples.md`
- May touch (link flips via `--fix`): `README.md`, `README.zh-CN.md`, `docs/en/README.md`, `docs/zh/README.md`, previously-migrated docs if they reference DataFrame
- Delete: the two split inputs

- [ ] **Step 1: Pre-flight (Task 0 Step 1) if not yet run this session.**
- [ ] **Step 2: Split `docs/DataFrame-Operations.md` → quality-pass both trees → gates (Playbook B steps 1–8) → commit:**

```bash
git rm -- docs/DataFrame-Operations.md
git add -- README.md README.zh-CN.md docs/en docs/zh
git diff --cached --name-only     # verify: legacy rm + 2 new files + flips only
git commit -m "docs(batch2): migrate DataFrame-Operations to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

- [ ] **Step 3: Split `docs/examples/DataFrame-Examples.md` → quality-pass both trees → gates → commit:**

```bash
git rm -- docs/examples/DataFrame-Examples.md
git add -- README.md README.zh-CN.md docs/en docs/zh
git diff --cached --name-only     # verify: legacy rm + 2 new files + flips only; NO uncommitted pair files
git commit -m "docs(batch2): migrate DataFrame-Examples to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

- [ ] **Step 4: Quality specifics for this pair**: `DataFrame`/`Column`/`ColumnType` API hand-verified (Playbook A rule 7); examples doc image depth `../../images/` if any; Quick Start = complete class (topic) / smallest complete example (examples); Examples section links `examples/DataFrame-Examples.md` ↔ `../DataFrame-Operations.md`; register report: publishEntry counts (via outside-repo scratch), any API-drift findings, book/ grep result.

---

### Task 2: Statistics-Operations

**Files:**
- Split input: `docs/Statistics-Operations.md` (1247 lines — the largest topic doc in this batch; if the single agent reports context exhaustion, it may pause quality-passing at a clean gate boundary and report DONE_WITH_CONCERNS with position, and a follow-up continuation will be dispatched)
- Create: `docs/en|zh/Statistics-Operations.md`
- May touch (link flips): `README.md`, `README.zh-CN.md`, `docs/en|zh/README.md`, `docs/en|zh/{Vector,Matrix,Math-Utilities}-Operations.md`, `docs/en|zh/examples/{Vector,Matrix,Math-Utilities}-Examples.md` if referencing
- Delete: `docs/Statistics-Operations.md`

- [ ] **Step 1: Split → read report (expect marker-heavy content: distribution tables, hypothesis-test lists) → quality-pass EN → quality-pass ZH → gates (Playbook B steps 1–8).** Distribution/`Stats` API + GMM/EM snippets hand-verified (rule 7). All annotated numeric claims (`≈0.399`, `≈0.975`, critical values, p-values) recomputed with Python `math`/`statistics` or the live library.
- [ ] **Step 2: Commit:**

```bash
git rm -- docs/Statistics-Operations.md
git add -- README.md README.zh-CN.md docs/en docs/zh
git diff --cached --name-only     # verify: legacy rm + 2 new files + flips (incl. 3×2 See Also flips in migrated docs)
git commit -m "docs(batch2): migrate Statistics-Operations to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 3: Statistics-Examples

**Files:**
- Split input: `docs/examples/Statistics-Examples.md` (1714 lines — largest doc of the batch; same continuation rule as Task 2)
- Create: `docs/en|zh/examples/Statistics-Examples.md`
- May touch (link flips): the four READMEs + `docs/en|zh/Statistics-Operations.md` (its topic counterpart, landed in Task 2) + any doc linking the examples
- Delete: `docs/examples/Statistics-Examples.md`

- [ ] **Step 1: Split → read report → quality-pass EN → quality-pass ZH → gates.** N7 watch: this file's size makes fence-link drift the most likely parity failure — keep code identical across trees. Quick Start = smallest complete example; links back to `../Statistics-Operations.md`.
- [ ] **Step 2: Commit:**

```bash
git rm -- docs/examples/Statistics-Examples.md
git add -- README.md README.zh-CN.md docs/en docs/zh
git diff --cached --name-only     # verify: legacy rm + 2 new files + flips only
git commit -m "docs(batch2): migrate Statistics-Examples to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 4: Carry-forward index polish (register item 13)

**Files:** `README.md`, `README.zh-CN.md`, `docs/en/README.md`, `docs/zh/README.md` (nothing else)

Batch-1 capstone found Complex/Sparse missing from learning paths and root Core Classes lists (root READMEs never linked them — pre-existing, deferred to "a later batch"). This batch is that later batch.

- [ ] **Step 1: Add the missing entries, matching surrounding style exactly:**
  - `docs/en/README.md` "Topic deep dives" list: add Complex + Sparse bullets (mimic the Statistics/DataFrame bullet shape: name, in-tree link, optional examples-link absence — Complex/Sparse have NO example docs, so no examples link; facade hint `IComplexVector`/`ISparseMatrix`).
  - `docs/zh/README.md`: Chinese mirrors of the same two bullets.
  - `README.md` "Core Classes Documentation": add `- [Complex Operations Documentation](docs/en/Complex-Operations.md)` and `- [Sparse Operations Documentation](docs/en/Sparse-Operations.md)` adjacent to the Vector/Matrix/DataFrame/Statistics rows (before/after matching alphabetical-or-batch grouping used there — inspect first).
  - `README.zh-CN.md`: Chinese mirrors with `docs/zh/` links.
- [ ] **Step 2: Gates**

```bash
python scripts/check_doc_links.py    # must stay 0 unresolved
grep -n 'Complex-Operations\|Sparse-Operations' README.md README.zh-CN.md docs/en/README.md docs/zh/README.md
# all four files show both docs, in-tree/root-correct links
```

- [ ] **Step 3: Commit:**

```bash
git add -- README.md README.zh-CN.md docs/en/README.md docs/zh/README.md
git diff --cached --name-only     # exactly these 4
git commit -m "docs(batch2): index Complex/Sparse in root and tree READMEs

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 5: Batch-2 acceptance

**Files:** none new — verification only, plus any fixes it surfaces (commit only if changes appear).

- [ ] **Step 1: Structure & deletion gates**

```bash
ls docs/*.md | wc -l              # 18 - 2 = 16
ls docs/examples/*.md | wc -l     # 11 - 2 = 9
diff <(cd docs/en && find . -name '*.md' | sort) <(cd docs/zh && find . -name '*.md' | sort)   # empty
test ! -f docs/DataFrame-Operations.md && test ! -f docs/Statistics-Operations.md && test ! -f docs/examples/DataFrame-Examples.md && test ! -f docs/examples/Statistics-Examples.md && echo LEGACY_GONE
```
Expected: `16`, `9`, empty diff, `LEGACY_GONE`.

- [ ] **Step 2: Template + markers + purity + stale**

```bash
# 24 migrated content files (index READMEs exempt): (8 batch-1 + 4 batch-2) × 2 trees
find docs/en docs/zh -name '*.md' ! -name 'README.md' | sort | xargs python scripts/check_doc_template.py
# expected: checked 24 markdown file(s): 0 problem(s), exit 0
grep -rn "TODO-i18n" docs/en docs/zh                            # empty
python scripts/han_purity_scan.py docs/en                       # only switcher + string-literal Han
python scripts/zh_fence_comment_scan.py docs/zh                 # only known false-positive classes
grep -rn 'HpcGraphExecutor\|AD\.tryHpcExecute\|HpcAutodiff\|Java 21\|column-major\|列主序\|MCLP/README.md\|MCQP/README.md\|DML/README.md' docs/en docs/zh   # empty
```

- [ ] **Step 3: Parity all 12 pairs**

```bash
for p in Vector-Operations Matrix-Operations Math-Utilities Complex-Operations Sparse-Operations DataFrame-Operations Statistics-Operations; do python scripts/split_bilingual_docs.py --parity docs/en/$p.md docs/zh/$p.md || echo "FAIL $p"; done
for p in Vector-Examples Matrix-Examples Math-Utilities-Examples DataFrame-Examples Statistics-Examples; do python scripts/split_bilingual_docs.py --parity docs/en/examples/$p.md docs/zh/examples/$p.md || echo "FAIL $p"; done
```
Expected: 12× `PARITY_OK`, no FAIL lines. (7 topic + 5 examples = 12.)

- [ ] **Step 4: Links + index flips**

```bash
python scripts/check_doc_links.py --fix
python scripts/check_doc_links.py    # expect scanned 28 file(s): 0 fixed, 0 unresolved (2 roots + 13 en + 13 zh)
grep -rn '\.\./DataFrame-Operations\.md\|\.\./Statistics-Operations\.md\|\.\./examples/DataFrame-Examples\.md\|\.\./examples/Statistics-Examples\.md' README.md README.zh-CN.md docs/en docs/zh   # empty — all flipped in-tree
```
Note: `../Optimization-Algorithms.md`-style links to NOT-yet-migrated docs remain — that is correct.

- [ ] **Step 5: Compile harness**

```bash
mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q
```
Expected: BUILD SUCCESS, `Tests run: 31`. Report `publishEntry` counts (recovered via outside-repo scratch harness — see Context). Fix doc examples on failure (Playbook A rule 7).

- [ ] **Step 6: Tool self-tests still green**

```bash
python scripts/split_bilingual_docs.py --self-test    # 61/61
python scripts/check_doc_links.py --self-test         # failures: 0
python scripts/check_doc_template.py --self-test      # 7/7
```

- [ ] **Step 7: Commit any acceptance fixes (ONLY if steps 1–6 surfaced changes)**

```bash
git add -- README.md README.zh-CN.md docs/en docs/zh scripts src/test/java/com/yishape/lab/docs
git status   # staged must be only acceptance fixes — anything unexpected = STOP and report
git commit -m "docs(batch2): acceptance fixes for data & statistics

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```
If steps 1–6 produced NO changes, commit nothing and say so.

---

## After batch 2

Batches 3–8 per design §4 (ML/DML → Optimization → Autodiff/op_schema → Signals/TimeSeries/Audio → Visualization/plot-gallery → Platform docs + global final check). Autonomous continuation authorized by user (2026-10-05): write each batch's plan, execute via subagent-driven-development, capstone, close, move on — no per-batch confirmation. Carry the deferred register (controller memory, items 1–14 + anything batch 2 adds) and these lessons forward: per-doc serial pipeline, atomicity check before every commit, outside-repo scratch for publishEntry, fragment hand-API-checks, `≈` for float annotations.
