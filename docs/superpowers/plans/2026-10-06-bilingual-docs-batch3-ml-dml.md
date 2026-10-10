# Batch 3 (Machine Learning & DML) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Each task must be dispatched with its own text PLUS the Playbook sections it references (A/B/C) pasted inline — subagents never read this file.

**Goal:** Migrate batch-3 ML/DML docs (Machine-Learning, DML-Operations + their two example docs) from mixed bilingual `docs/*.md` into the `docs/en/` + `docs/zh/` mirror trees with quality passes, deleting each legacy file in the same commit that lands its bilingual pair; then batch acceptance. Includes the design-mandated DDML paper-claim verification (design §4 batch 3).

**Architecture:** Same pipeline as batches 1–2 (`docs/superpowers/plans/2026-10-05-bilingual-docs-batch1-core-types.md`, `...batch2-data-stats.md` — both fully executed and capstone-approved): split → quality-pass EN (authority) → proofread ZH from finished EN → gates → legacy `git rm` in the same commit → one commit per source doc. Batch-1/2 lessons (commit atomicity, publishEntry limitation, mvn-gate fallback, over-broad grep) are baked into the Playbooks below.

**Tech Stack:** Python 3 stdlib scripts (`scripts/`), JUnit 5 doc-example compile harness (`src/test/java/com/yishape/lab/docs/`), Maven, git-bash on Windows.

---

## Context you need (read before any task)

### Tooling inventory (green at plan time; batch-2 acceptance values)

| Tool | Command | Green value |
|------|---------|-------------|
| Splitter | `python scripts/split_bilingual_docs.py INPUT.md --en-out EN.md --zh-out ZH.md` | `--self-test` → `61/61 passed` |
| Link checker | `python scripts/check_doc_links.py [--fix]` | `--self-test` → `self-test failures: 0`; surface run → `scanned 28 file(s): 0 fixed, 0 unresolved` (grows to 36 this batch: 2 roots + 17 en + 17 zh) |
| Template checker | `python scripts/check_doc_template.py PATH...` | `--self-test` → `7/7 passed`. **Run ONLY on content files — never on tree READMEs** (they lack TOC/See Also structure; 5 false findings) |
| Parity | `python scripts/split_bilingual_docs.py --parity A B` | exit 0; fences + `](target)` counts |
| Han purity | `python scripts/han_purity_scan.py PATH...` | `--self-test` 10 cases |
| ZH fence comments | `python scripts/zh_fence_comment_scan.py PATH...` | `--self-test` 13 cases (boolean value-literals fixed in `a635f92`) |
| Compile harness | `mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q` | `Tests run: 31` BUILD SUCCESS. **If testCompile breaks due to unrelated WIP churn** (e.g. a committed test calling a method an uncommitted WIP change removed), fall back to `mvn compile -q && mvn surefire:test -Dtest='...'` — try plain `mvn test` first each task; WIP moves |
| CJK greps | Python fallback when shell grep misbehaves on CJK patterns | — |

Split report lands at `target/doc-split-report/<en-out-name>.report.md`. Split is deterministic and **overwrites its outputs — never re-run the splitter after the quality pass**.

**Surefire limitation (batch-1 lesson):** surefire does NOT surface `TestReporter.publishEntry` in console/XML/TXT output. To report snippet counts, run `DocSnippetExtractor.scanFile` in a scratch class OUTSIDE the repo — never inside the repo.

### The five TODO-i18n marker shapes (every one must be resolved in quality pass)

1. `> **TODO-i18n:** … original below:` blockquote (missing counterpart paragraph / list-tail / description)
2. inline `**TODO-i18n:** …` prefix inside list items
3. code-comment rewrite: `// TODO-i18n: …`, `# TODO-i18n: …`, `/** TODO-i18n: … */` → replace comment body with the translation
4. `<!-- TODO-i18n: translate this table -->` before unsplit tables
5. `## [TODO-i18n] …` heading rewrite for untranslated titles

(The 4 batch-3 sources currently contain ZERO markers — `grep -rn TODO-i18n <4 files>` = 0 — but the split may generate them; enumerate from the split report.)

### Deferred-register dispositions for this batch (register = batches 3–8 must dispose each item)

- **Register item 9 (book/ dangling-link rule)** → **1 HIT FOUND**: `book/Chapter1_LinearAlgebra/1.5.Applications.md:302` links `docs/examples/Machine-Learning-Examples.md` (label + `../../docs/examples/...` href). The task that DELETES that legacy file (Task 2) must flip the book link to `docs/zh/examples/Machine-Learning-Examples.md` (book is Chinese) at correct depth — link target only, no content edits. Re-grep all 4 names in every task anyway.
- **Register item 14 (batch-1 lessons):** (a) commit atomicity — serial per-doc processing, `git diff --cached --name-only` before every commit, `git restore --staged` anything unexpected; (b) publishEntry → outside-repo scratch; (c) mvn gate = the 3 doc tests; (d) mvn gate fallback applies when WIP breaks testCompile.
- **Register item 17 (batch-2 capstone notes):** (a) `promotion/` is gitignored — local-only, never blocks a batch; (b) **legacy-form grep in acceptance must scope correctly** — `../X.md` from inside `docs/{en,zh}/examples/` is the CORRECT in-tree relative path (not a defect; batch-2's plan pattern was over-broad); (c) try plain `mvn test` first; (d) never run template checker on tree READMEs.
- Register items 10–12, 15, 16 (src/ observations incl. DataFrame + Gamma) — NOT this batch (dedicated src commits). Item 6 (plot-gallery) → batch 7. Item 13 done (batch-2). Item 3 (unspaced pairs) waived → TODO-i18n. Item 4 (parity counts fence links) = N7 watch, never pad. Item 5 (`stripComments` text-block edges) — watch only.
- **batch-2 cosmetic drift** — do NOT retrofit earlier batches; this batch applies its OWN consistent style; convergence opportunistic only when a file is already touched for a link flip.

### Playbook A — quality-pass rules (applies to every migrated file)

1. **EN is the authority.** Fix structure/content in the EN version first; then proofread the ZH version **against the finished EN version** (not merely against the split draft). ZH must read as native Chinese prose — no leftover English paragraphs (design §6 语言纯度), no translationese where avoidable.
2. **Resolve every TODO-i18n marker** (all five shapes above). End state of `grep -rn "TODO-i18n" docs/en/<Name>.md docs/zh/<Name>.md` is empty.
3. **Template** (design §2), two tiers:
   - **Scripted** (checker green required): switcher line in the correct language form, `## Table of Contents` / `## 目录`, `## Quick Start` / `## 快速上手`, `## See Also` / `## 相关文档`.
   - **Quality-pass owned** (judgment; reviewers verify): single-language H1; switcher line **directly under H1** (`**English** | [简体中文](../zh/<same-name>)` in EN, mirrored in ZH; examples use `../../zh/examples/<same-name>`); one-line positioning sentence naming the facade (`ML`, `ML.dml`, …); Quick Start body is a **complete runnable class** (imports + `public class` + `main`); free-form core sections; `## Examples` / `## 示例` section present (topic docs link to `examples/<Name>-Examples.md`; example docs link back to their topic guide); `## See Also` / `## 相关文档` links meaningful up/downstream docs. For example docs Quick Start = the smallest complete example in the file.
4. **Code comments follow file language**: EN files English comments, ZH files Chinese comments. Code identifiers, API names, math symbols, string literals stay untranslated.
5. **Stale content** must not survive (Playbook C grep). Also fix in-pass: broken links found by the reports/`check_doc_links.py`, wrong years, competitor-library names, `Java 21`→`Java 25`, HPC DL-removal residues (§2a of CLAUDE.md: `HpcGraphExecutor`/`AD.tryHpcExecute`/`HpcAutodiff` are gone — any doc teaching them is stale).
6. **N7 watch**: comment translation must keep the fence-internal `](target)` shapes identical between trees (they are code, not prose). If a pair fails `--parity`, diff the link shapes; fix real asymmetry, never pad.
7. **Compile errors are alarms**: `DocExampleCompileTest` failures are API-drift clues. Per CLAUDE.md §7f three-phase: find root cause, fix the **documentation example**, never the library code. **The compile harness only compiles complete classes — fragment fences are API-checked by hand**: before the gate step, verify EVERY snippet (fragment or complete) against the real API signatures (read the facade/impl sources), and recompute every numeric claim in comments (`// ≈0.975` style — use `≈` for float results). Non-compiling fragments, wrong return-type assumptions, and wrong annotated outputs are review blockers. When in doubt, wrap the snippet in a real class and `javac -cp target/classes` it in a scratch dir OUTSIDE the repo.
8. **ZH purity manual sweep (the automated scans MISS these classes)**: bilingual string literals (e.g. `"前几行 / First few rows"` left in a ZH file), English prose comments inside ZH fences, whole leftover English paragraphs in ZH prose. Sweep both files by hand before gates.

### Playbook B — per-doc pipeline commands (parameterize `<Name>`; batch = batch3)

**Process ONE doc fully (split → quality pass → gates → commit) before starting the next. Serial execution is a commit-atomicity requirement — a batch run of two pairs' splits caused a cross-commit pair split in batch 1 (fixed by history rewrite).**

```bash
# 1. split (deterministic; overwrites drafts — NEVER re-run after the quality pass)
python scripts/split_bilingual_docs.py docs/<Name>.md --en-out docs/en/<Name>.md --zh-out docs/zh/<Name>.md
# examples variant: docs/examples/<Name>.md -> docs/en/examples/<Name>.md, docs/zh/examples/<Name>.md

# 2. quality-pass both trees per Playbook A (report at target/doc-split-report/<Name>.report.md;
#    read it first — enumerate every marker and 无法拆分 block)

# 3. template check (content file only — NEVER tree READMEs)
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
#   expected scan count grows +2 per migrated doc: Task 1 → 30, Task 2 → 32, Task 3 → 36

# 8. compile harness (fix DOC on failure, per Playbook A rule 7)
mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q
#   if testCompile fails on files YOU did not touch (WIP churn): mvn compile -q &&
#   mvn surefire:test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest'
#   expect Tests run: 31 BUILD SUCCESS either way

# 8b. book/ link flip (register item 9): re-grep ALL 4 names every task; flip hits only when
#     the target legacy file is being deleted in THIS commit (else leave for its task)
grep -rn 'docs/Machine-Learning\.md\|docs/DML-Operations\.md\|docs/examples/Machine-Learning-Examples\.md\|docs/examples/DML-Examples\.md' book/

# 9. commit (one commit per source doc) — ATOMICITY CHECK first:
git add -- README.md README.zh-CN.md docs/en docs/zh
git diff --cached --name-only
#   MUST contain: D docs/<Name>.md (or D docs/examples/<Name>.md), A exactly that pair's
#   2 files, plus link flips you made (4 READMEs, in-tree indexes, previously-migrated
#   docs touched by --fix, book/ if applicable). If a NOT-yet-committed doc's files appear
#   → STOP, unstage them (`git restore --staged <path>` — safe), then commit.
git commit -m "docs(batch3): migrate <Name> to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Playbook C — stale-content grep (must be empty on migrated files)

```bash
grep -rn 'HpcGraphExecutor\|AD\.tryHpcExecute\|HpcAutodiff\|Java 21\|column-major\|列主序\|MCLP/README.md\|MCQP/README.md\|DML/README.md' docs/en docs/zh
```

### File structure (batch 3)

| Source (delete at its commit) | Create | Size (lines) | Java fences |
|-------------------------------|--------|--------------|-------------|
| `docs/Machine-Learning.md` | `docs/en|zh/Machine-Learning.md` | 1754 (largest topic doc so far) | 49 |
| `docs/examples/Machine-Learning-Examples.md` | `docs/en|zh/examples/Machine-Learning-Examples.md` | 1121 | 24 |
| `docs/DML-Operations.md` | `docs/en|zh/DML-Operations.md` | 214 | 4 |
| `docs/examples/DML-Examples.md` | `docs/en|zh/examples/DML-Examples.md` | 417 | 20 |

No images in any of the 4. Total 3506 lines, 97 java fences.

**API context (verify everything against source — do not assume):**
- `ML` facade (`com.yishape.lab.math.ml`): sub-facade fields `clf` `reg` `dr` `clu` `dml` `preproc` (wrapper classes `ClfWrapper`/`RegWrapper`/`DrWrapper`/`CluWrapper`/`DmlWrapper`/`PreprocWrapper`), plus `MLType`, `ISerializableModel`, `YsdArchive`/`YsdFormat` if the docs cover serialization.
- Sub-packages: `ml.clf` `ml.reg` `ml.dr` `ml.clu` `ml.dml` `ml.metric` `ml.preprocessing` (ALL VERIFIED on disk this session).
- **Known stale claim (plan-time verified, handle carefully — NOT a blind rename):** `docs/DML-Operations.md:65` says PCA/LDA/SVD/t-SNE/UMAP 降维算法 live in `com.yishape.lab.math.ml.dimreduce` — **no such package exists**. Facts on disk: `ml.dr` = `RerePCA/RereKernelPCA/RereSVD/RereTSNE/RereUMAP/RereFA/RereNMF` (note: NO LDA there); LDA has two homes — `ml/clf/lda/RereLDA` (classifier) and `ml.dml.llda.LldaDml` (supervised dim reduction, see table row `:70`). The quality pass must rewrite the note to match reality (e.g. point PCA/SVD/t-SNE/UMAP at `ml.dr`, and either drop LDA from that list or say where it actually lives) — verify against `DmlWrapper`/`DrWrapper` before writing; do not invent a third home.
- DDML implementation lives at `src/main/java/com/yishape/lab/math/ml/dml/ddml/` (plus sibling `anmm/cmoml/dmleig/...`) — the DDML paper-claim verification reads this source.
- **`ml.clu.KMeansPlusPlus` EXISTS** (`src/main/java/com/yishape/lab/math/ml/clu/KMeansPlusPlus.java`, `implements IClustering`) — batch-2's "KMeansPlusPlus doesn't exist" correction was Stats/GMM-scoped (`GaussianMixtureModel.initializeWithKMeansPlusPlus`); do NOT blindly apply it here. Verify which one each snippet means.
- Legacy claims to verify specifically: `setRegularization(λ₁, λ₂)` L1/L2/ElasticNet auto-inference (docs claim NO `setRegularizationType` method exists — check), `getRegularizationDescription()`, `fit` printing regularization/loss.
- **DDML paper claims (design §4 batch 3 mandate)**: DML docs contain paper/algorithm prose (DDML = 自主研发/proprietary). Verify every paper citation, formula, and claimed property against the actual `ml.dml`/`ml.metric` sources; correct or hedge what the code does not implement; do not invent citations.
- Return-type traps from earlier batches still apply: reductions return 1-element vectors (`*Value()` scalars); verify every assignment's target type; predictions/encoders return types (`int[]` vs `List` vs vectors) — hand-check.
- **Legacy relative-link warning**: the legacy files contain pre-existing broken `../` forms (e.g. `docs/DML-Operations.md` links `](../Machine-Learning.md)` which resolves OUTSIDE `docs/`; legacy files are NOT scanned by `check_doc_links.py` so these were never caught). The split output must use **correct in-tree targets** (`Machine-Learning.md` same-dir; `examples/DML-Examples.md` from topic; `../Machine-Learning.md` from `examples/` subdirs) — the checker WILL scan the tree files.

**Known reference targets (links INTO these docs, all must end up flipped):**
- Root `README.md:753,754,771,772` and `README.zh-CN.md` same lines → `docs/en|zh/...` forms.
- `docs/en|zh/README.md`: learning-path bullets (:41-42 en / :37-38 zh) + Files-table rows (:62-63 en / :58-59 zh) → in-tree form.
- Migrated docs linking in: `docs/en|zh/DataFrame-Operations.md` (See Also → `../Machine-Learning.md` becomes `Machine-Learning.md`), `docs/en|zh/examples/DataFrame-Examples.md` (`../../examples/Machine-Learning-Examples.md` becomes `Machine-Learning-Examples.md`), `docs/en|zh/Statistics-Operations.md` (See Also → `Machine-Learning.md`).
- `book/Chapter1_LinearAlgebra/1.5.Applications.md:302` → flip to `docs/zh/examples/Machine-Learning-Examples.md` at Task 2's commit (label is `docs/examples/Machine-Learning-Examples.md`; keep label truthful when flipping — label and href may both change; it's a Chinese tutorial).
- Cross-links AMONG the 4 sources (flipped to in-tree as each migrates): `DML-Operations` → `Machine-Learning.md` (+ heading anchor `#降维算法-dimensionality-reduction-algorithms`) and `examples/DML-Examples.md`; `DML-Examples` → `../Machine-Learning.md` (+ same anchor); `Machine-Learning-Examples` → prose references to `Machine-Learning.md` (「正则化参数与 API」section — check if linked or just named).

**Anchor warning:** the DML docs link the ZH heading anchor `#降维算法-dimensionality-reduction-algorithms`. After the split, the EN tree's Machine-Learning heading is ENGLISH → its anchor differs. Each tree must link its OWN language's anchor (verify the heading exists in that tree). `check_doc_links.py` validates files, not anchors — this is a hand-check.

Links to not-yet-migrated docs (batch 4+: `../Optimization-Algorithms.md` etc.) keep pointing at legacy files until their batch.

---

### Task 0: Pre-flight

**Files:** none

- [ ] **Step 1: Confirm the harness is still green before touching anything**

```bash
python scripts/split_bilingual_docs.py --self-test          # 61/61 passed
python scripts/check_doc_links.py --self-test               # self-test failures: 0
python scripts/check_doc_template.py --self-test            # 7/7 passed
python scripts/han_purity_scan.py --self-test               # failures: 0
python scripts/zh_fence_comment_scan.py --self-test         # failures: 0 (13 cases)
python scripts/check_doc_links.py                           # scanned 28 file(s): 0 fixed, 0 unresolved
git status --short | wc -l                                  # ~300+ pre-existing WIP files — untouched by us
git log --oneline -3                                        # batch-2 chain intact, tip 1914ac3
```
Any deviation → STOP and report (do not "fix" pre-existing drift silently). No commit (Task 0 creates nothing).

---

### Task 1: Machine-Learning (topic, 1754 lines)

**Files:**
- Split input: `docs/Machine-Learning.md`
- Create: `docs/en/Machine-Learning.md`, `docs/zh/Machine-Learning.md`
- May touch (link flips): `README.md`, `README.zh-CN.md`, `docs/en/README.md`, `docs/zh/README.md`, `docs/en|zh/{DataFrame,Statistics}-Operations.md`
- Delete: `docs/Machine-Learning.md`

- [ ] **Step 1: Pre-flight (Task 0 Step 1) if not yet run this session.**
- [ ] **Step 2: Split → quality-pass EN → quality-pass ZH → gates (Playbook B steps 1–8).** Largest topic doc so far (1754 lines, 49 fences): if context exhaustion approaches, pause at a clean gate boundary and report DONE_WITH_CONCERNS with exact position — continuation will be dispatched; do not rush the quality pass. ML API hand-verified per Playbook A rule 7; all numeric claims (accuracies, distances, convergence values, formula examples) recomputed; `setRegularization` inference claims checked against `RereLinearRegression` source.
- [ ] **Step 3: Commit:**

```bash
git rm -- docs/Machine-Learning.md
git add -- README.md README.zh-CN.md docs/en docs/zh
git diff --cached --name-only     # verify: legacy rm + 2 new files + flips only
git commit -m "docs(batch3): migrate Machine-Learning to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 2: Machine-Learning-Examples (1121 lines)

**Files:**
- Split input: `docs/examples/Machine-Learning-Examples.md`
- Create: `docs/en|zh/examples/Machine-Learning-Examples.md`
- May touch: four READMEs, `docs/en|zh/Machine-Learning.md` (topic counterpart from Task 1 — its `## Examples` section links `examples/Machine-Learning-Examples.md`), `docs/en|zh/examples/DataFrame-Examples.md`, **`book/Chapter1_LinearAlgebra/1.5.Applications.md`** (the :302 flip — this task deletes the target)
- Delete: `docs/examples/Machine-Learning-Examples.md`

- [ ] **Step 1: Split → quality-pass both trees → gates (Playbook B steps 1–8b) → book/ flip (`:302` → `docs/zh/examples/Machine-Learning-Examples.md`, link target only).** N7 watch on fence links. Quick Start = smallest complete example; link back to `../Machine-Learning.md`.
- [ ] **Step 2: Commit:**

```bash
git rm -- docs/examples/Machine-Learning-Examples.md
git add -- README.md README.zh-CN.md docs/en docs/zh book/Chapter1_LinearAlgebra/1.5.Applications.md
git diff --cached --name-only     # verify: legacy rm + 2 new files + flips only (incl. book line)
git commit -m "docs(batch3): migrate Machine-Learning-Examples to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 3: DML-Operations + DML-Examples (214 + 417 lines — one task, two serial commits)

**Files:**
- Split inputs: `docs/DML-Operations.md`, `docs/examples/DML-Examples.md`
- Create: `docs/en|zh/DML-Operations.md`, `docs/en|zh/examples/DML-Examples.md`
- May touch: four READMEs, `docs/en|zh/Machine-Learning.md` (inbound from DML docs), any migrated doc referencing DML
- Delete: both split inputs (each in its own commit)

- [ ] **Step 1: Split DML-Operations → quality-pass → gates → commit** `docs(batch3): migrate DML-Operations to en/zh trees`.
  - **DDML paper verification (design §4 mandate)**: enumerate every paper/algorithm claim (citations, formulas, convergence/property statements, 「自主研发」framing); verify against `ml.dml`/`ml.metric` sources; hedge/correct what code doesn't implement; never invent citations. If a claim references an external paper you cannot verify, keep it only if the legacy doc already asserted it and mark it for the report (do not delete attribution, do not fabricate).
  - Anchor hand-check: `#降维算法-...` links → per-tree own-language anchor against the Task-1 Machine-Learning heading.
  - Legacy broken `../Machine-Learning.md` links (resolves outside docs/) → correct in-tree `Machine-Learning.md`.
- [ ] **Step 2: Split DML-Examples → quality-pass → gates → commit** `docs(batch3): migrate DML-Examples to en/zh trees`. Same anchor/link corrections (`../Machine-Learning.md` from examples dir is in-tree-correct post-migration).

```bash
# after each doc, per Playbook B:
git rm -- docs/DML-Operations.md
git add -- README.md README.zh-CN.md docs/en docs/zh
git diff --cached --name-only     # legacy rm + 2 new files + flips only — serial, check between commits
git commit -m "docs(batch3): migrate DML-Operations to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"

# then the examples doc likewise:
git rm -- docs/examples/DML-Examples.md
# ... gates ... then:
git commit -m "docs(batch3): migrate DML-Examples to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 4: Batch-3 acceptance

**Files:** none new — verification only, plus any fixes it surfaces (commit only if changes appear).

- [ ] **Step 1: Structure & deletion gates**

```bash
ls docs/*.md | wc -l              # 16 - 2 = 14   (batch 3 deletes 2 TOP-LEVEL files; examples are counted on the next line)
ls docs/examples/*.md | wc -l     # 9 - 2 = 7
diff <(cd docs/en && find . -name '*.md' | sort) <(cd docs/zh && find . -name '*.md' | sort)   # empty
test ! -f docs/Machine-Learning.md && test ! -f docs/DML-Operations.md && test ! -f docs/examples/Machine-Learning-Examples.md && test ! -f docs/examples/DML-Examples.md && echo LEGACY_GONE
```
Expected: `14`, `7`, empty diff, `LEGACY_GONE`. (Corrected 2026-10-06: original wrote `16 - 2 = 12` — arithmetic + subtraction error; spec reviewer of Task 3 measured 14.)

- [ ] **Step 2: Template + markers + purity + stale**

```bash
find docs/en docs/zh -name '*.md' ! -name 'README.md' | sort | xargs python scripts/check_doc_template.py
# expected: checked 32 markdown file(s): 0 problem(s), exit 0  — content files only, tree READMEs excluded by ! -name
grep -rn "TODO-i18n" docs/en docs/zh                            # empty
python scripts/han_purity_scan.py docs/en                       # only switcher + string-literal Han
python scripts/zh_fence_comment_scan.py docs/zh                 # exit 0
grep -rn 'HpcGraphExecutor\|AD\.tryHpcExecute\|HpcAutodiff\|Java 21\|column-major\|列主序\|MCLP/README.md\|MCQP/README.md\|DML/README.md' docs/en docs/zh   # empty
```

- [ ] **Step 3: Parity all 16 pairs**

```bash
for p in Vector-Operations Matrix-Operations Math-Utilities Complex-Operations Sparse-Operations DataFrame-Operations Statistics-Operations Machine-Learning DML-Operations; do python scripts/split_bilingual_docs.py --parity docs/en/$p.md docs/zh/$p.md || echo "FAIL $p"; done
for p in Vector-Examples Matrix-Examples Math-Utilities-Examples DataFrame-Examples Statistics-Examples Machine-Learning-Examples DML-Examples; do python scripts/split_bilingual_docs.py --parity docs/en/examples/$p.md docs/zh/examples/$p.md || echo "FAIL $p"; done
```
Expected: 16× `PARITY_OK`, no FAIL lines (9 topic + 7 examples).

- [ ] **Step 4: Links + index flips**

```bash
python scripts/check_doc_links.py --fix
python scripts/check_doc_links.py    # expect scanned 36 file(s): 0 fixed, 0 unresolved (2 roots + 17 en + 17 zh)
# legacy-form check — SCOPED CORRECTLY (batch-2 lesson: ../X.md from examples/ dirs is VALID in-tree):
grep -rn '\.\./Machine-Learning\.md\|\.\./DML-Operations\.md' README.md README.zh-CN.md docs/en/*.md docs/zh/*.md   # topic-level: expect empty
grep -rn '\.\./examples/Machine-Learning-Examples\.md\|\.\./examples/DML-Examples\.md' README.md README.zh-CN.md docs/en docs/zh   # expect empty
# from examples dirs, the SAME-dir / ../topic forms are correct — do not flag:
#   docs/{en,zh}/examples/X.md → `Machine-Learning.md` is wrong there (needs ../); `../Machine-Learning.md` is right
grep -rn 'docs/Machine-Learning\.md\|docs/DML-Operations\.md\|docs/examples/Machine-Learning-Examples\.md\|docs/examples/DML-Examples\.md' README.md README.zh-CN.md book/   # empty — all flipped
```
Note: `../Optimization-Algorithms.md`-style links to NOT-yet-migrated docs remain — that is correct.

- [ ] **Step 5: Compile harness**

```bash
mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q
# fallback if WIP broke testCompile: mvn compile -q && mvn surefire:test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest'
```
Expected: BUILD SUCCESS, `Tests run: 31`. Report `publishEntry` counts (outside-repo scratch) if reporting counts. Fix doc examples on failure (Playbook A rule 7).

- [ ] **Step 6: Tool self-tests still green**

```bash
python scripts/split_bilingual_docs.py --self-test    # 61/61
python scripts/check_doc_links.py --self-test         # failures: 0
python scripts/check_doc_template.py --self-test      # 7/7
python scripts/han_purity_scan.py --self-test         # failures: 0
python scripts/zh_fence_comment_scan.py --self-test   # failures: 0 (13)
```

- [ ] **Step 7: Commit any acceptance fixes (ONLY if steps 1–6 surfaced changes)**

```bash
git add -- README.md README.zh-CN.md docs/en docs/zh scripts src/test/java/com/yishape/lab/docs
git diff --cached --name-only   # staged must be only acceptance fixes — anything unexpected = STOP and report
git commit -m "docs(batch3): acceptance fixes for ML & DML

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```
If steps 1–6 produced NO changes, commit nothing and say so.

---

## After batch 3

1. Two-stage reviews were per-task; capstone review for the WHOLE batch (fresh agent, seam checks: atomicity per commit, no WIP contamination, fix-survival, register dispositions, plan-deviation evaluation, batch consistency, nothing dangling).
2. Update register (`memory/batch0-bilingual-docs-deferred-register.md`): mark batch-3 closed; dispose batch-3 items (book flip done, new carry-forwards).
3. Then batch 4 (最优化: Optimization-Algorithms, MCLP, MCQP + 2 examples; MCQP has no example doc) — plan auto-written per standing authorization (2026-10-05: 「后续批次直接自动开写，别再问我」), no user confirmation.
