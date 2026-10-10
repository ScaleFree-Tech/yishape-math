# Batch 4 (Optimization) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Each task must be dispatched with its own text PLUS the Playbook sections it references (A/B/C) pasted inline — subagents never read this file.

**Goal:** Migrate batch-4 optimization docs (Optimization-Algorithms, MCLP-Operations, MCQP-Operations + Optimization-Examples, MCLP-Examples — MCQP has no example doc per design §4) from mixed bilingual `docs/*.md` into the `docs/en/` + `docs/zh/` mirror trees with quality passes, deleting each legacy file in the same commit that lands its bilingual pair; then batch acceptance.

**Architecture:** Same pipeline as batches 1–3 (`...batch1-core-types.md`, `...batch2-data-stats.md`, `...batch3-ml-dml.md` — all executed and capstone-approved): split → quality-pass EN (authority) → proofread ZH from finished EN → gates → legacy `git rm` in the same commit → one commit per source doc. Batch-1/2/3 lessons (commit atomicity, publishEntry limitation, mvn-gate fallback + encoding fallback, over-broad grep, string-literal ruling, measured plan numbers) are baked into the Playbooks below.

**Tech Stack:** Python 3 stdlib scripts (`scripts/`), JUnit 5 doc-example compile harness (`src/test/java/com/yishape/lab/docs/`), Maven, git-bash on Windows.

---

## Context you need (read before any task)

### Tooling inventory (green at plan time; batch-3 acceptance values)

| Tool | Command | Green value |
|------|---------|-------------|
| Splitter | `python scripts/split_bilingual_docs.py INPUT.md --en-out EN.md --zh-out ZH.md` | `--self-test` → `61/61 passed` |
| Link checker | `python scripts/check_doc_links.py [--fix]` | `--self-test` → `self-test failures: 0`; surface run → `scanned 36 file(s): 0 fixed, 0 unresolved` (grows +2 per migrated doc this batch: 38 → 40 → 42 → 44 → **46** = 2 roots + 22 en + 22 zh) |
| Template checker | `python scripts/check_doc_template.py PATH...` | `--self-test` → `7/7 passed`. **Run ONLY on content files — never on tree READMEs** (they lack TOC/See Also structure → false findings). Surface at acceptance: **42** content files (32 + 10) |
| Parity | `python scripts/split_bilingual_docs.py --parity A B` | exit 0; fences + `](target)` counts. Acceptance: **21 pairs** (12 topic + 9 examples) |
| Han purity | `python scripts/han_purity_scan.py PATH...` | `--self-test` → 10 cases |
| ZH fence comments | `python scripts/zh_fence_comment_scan.py PATH...` | `--self-test` → 13 cases |
| Compile harness | `mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q` | `Tests run: 31` BUILD SUCCESS. **Fallback order (register item 26):** (1) plain `mvn test` first each task; (2) pre-existing UTF-8 unmappable chars in WIP `GpuConfig.java:101` → add `-Dmaven.compiler.encoding=UTF-8`; (3) testCompile broken by unrelated WIP churn → `mvn compile -q && mvn surefire:test -Dtest='...'`. WIP moves — record which fallback was used |
| CJK greps | Python fallback when shell grep misbehaves on CJK patterns | — |

Split report lands at `target/doc-split-report/<en-out-name>.report.md`. Split is deterministic and **overwrites its outputs — never re-run the splitter after the quality pass**.

**Surefire limitation (batch-1 lesson):** surefire does NOT surface `TestReporter.publishEntry` in console/XML/TXT output. To report snippet counts, run `DocSnippetExtractor.scanFile` in a scratch class OUTSIDE the repo — never inside the repo.

### The five TODO-i18n marker shapes (every one must be resolved in quality pass)

1. `> **TODO-i18n:** … original below:` blockquote (missing counterpart paragraph / list-tail / description)
2. inline `**TODO-i18n:** …` prefix inside list items
3. code-comment rewrite: `// TODO-i18n: …`, `# TODO-i18n: …`, `/** TODO-i18n: … */` → replace comment body with the translation
4. `<!-- TODO-i18n: translate this table -->` before unsplit tables
5. `## [TODO-i18n] …` heading rewrite for untranslated titles

(All 5 batch-4 sources currently contain ZERO markers — verified at plan time — but the split may generate them; enumerate from the split report.)

### Standing rulings carried from batch 3

- **String literals (register item 24):** data-bearing literals (labels compared/counted/looked-up, paths, map keys) must be byte-identical EN==ZH; pure println/presentation labels MAY be translated (`"pass = "` → `"通过 = "`` precedent).
- **Anchors are hand-verified per tree** — `check_doc_links.py` validates files, NOT anchors. Every `#anchor` in a link must be checked against the actual heading in THAT tree (ZH headings change on split: `## 概述 / Overview` → EN `## Overview` / ZH `## 概述`).
- **Plan numbers are measured (register item 25)** — every count in this plan was measured by the controller on 2026-10-06; subagents re-measure and report actuals, never assume.

### Deferred-register dispositions for this batch

- **Register item 9 (book/ rule):** preliminary grep of all 5 names in `book/` → ZERO hits (measured). Re-grep ALL 5 names in `book/` in every task anyway (rule stands); flip only when the target is deleted in THIS commit.
- **Register items 14 (batch-1) / 17 (batch-2) / 24–26 (batch-3):** process lessons, baked into Playbooks A/B/C below.
- **Register items 18–23 (src observations: linear fit regularization, logistic result-null, ensemble placeholders, XGBoost, ML.java Javadoc, LMNN WIP ClassCast):** ML-scoped — NOT this batch; they are dedicated-src-commit items and none of the batch-4 docs cover ML.
- Item 6 (plot-gallery) → batch 7. Items 10/11/12/15/16 → src commits / owning batches. Items 1–5 → tools already exist / watch-only.
- **McqpResult known-issue watch (memory `mcqp-validation-known-issues`):** `getIndividualResults()` entries are per-priority (one per lexicographic objective, see `McqpResult`), NOT necessarily equal in count to `getSolutions()`. Batch-4 docs must NOT claim the two lists are equal-length or zip-parallel. Plan-time grep found no such claim in the 5 sources — guard against introducing one.
- **batch-2 cosmetic drift rule:** do NOT retrofit earlier batches; this batch applies its OWN consistent style.

### Playbook A — quality-pass rules (applies to every migrated file)

1. **EN is the authority.** Fix structure/content in the EN version first; then proofread the ZH version **against the finished EN version** (not merely against the split draft). ZH must read as native Chinese prose — no leftover English paragraphs (design §6 语言纯度), no translationese where avoidable.
2. **Resolve every TODO-i18n marker** (all five shapes above). End state of `grep -rn "TODO-i18n" docs/en/<Name>.md docs/zh/<Name>.md` is empty.
3. **Template** (design §2), two tiers:
   - **Scripted** (checker green required): switcher line in the correct language form, `## Table of Contents` / `## 目录`, `## Quick Start` / `## 快速上手`, `## See Also` / `## 相关文档`.
   - **Quality-pass owned** (judgment; reviewers verify): single-language H1; switcher line **directly under H1** (`**English** | [简体中文](../zh/<same-name>)` in EN, mirrored in ZH; examples use `../../zh/examples/<same-name>`); one-line positioning sentence naming the facade (`Opts`, `Opts.mclp`, `Opts.mcqp`); Quick Start body is a **complete runnable class** (imports + `public class` + `main`); free-form core sections; `## Examples` / `## 示例` section in TOPIC docs linking `examples/<Name>-Examples.md`, and example docs link back to their topic guide; `## See Also` / `## 相关文档` links meaningful up/downstream docs. For example docs Quick Start = the smallest complete example in the file.
   - **Heading renames the split will NOT get right on its own:** legacy `## 快速使用` (MCQP:87) → `## Quick Start`/`## 快速上手`; legacy `## 相关文档 / Related Documents` → EN must be `## See Also` (ZH keeps `## 相关文档`). **None of the 5 sources has a TOC** — quality pass ADDS one to each file (both languages, real anchors hand-checked). `Optimization-Examples` has neither Quick Start nor See Also — add both; `MCLP-Operations` and `MCLP-Examples` lack Quick Start — add.
4. **Code comments follow file language**: EN files English comments, ZH files Chinese comments. Code identifiers, API names, math symbols, string literals stay untranslated.
5. **Stale content** must not survive (Playbook C grep). Also fix in-pass: broken links found by the reports/`check_doc_links.py`, wrong years, competitor-library names, `Java 21`→`Java 25`, HPC DL-removal residues (§2a of CLAUDE.md: `HpcGraphExecutor`/`AD.tryHpcExecute`/`HpcAutodiff` are gone — any doc teaching them is stale; traditional-optimization HPC like `RustOWLQN`/`HpcOptimizers` is RETAINED and may legitimately appear).
6. **N7 watch**: comment translation must keep the fence-internal `](target)` shapes identical between trees (they are code, not prose). If a pair fails `--parity`, diff the link shapes; fix real asymmetry, never pad.
7. **Compile errors are alarms**: `DocExampleCompileTest` failures are API-drift clues. Per CLAUDE.md §7f three-phase: find root cause, fix the **documentation example**, never the library code. **The compile harness only compiles complete classes — fragment fences are API-checked by hand**: before the gate step, verify EVERY snippet (fragment or complete) against the real API signatures (read the facade/impl sources), and recompute every numeric claim in comments (`// ≈0.975` style — use `≈` for float results). Non-compiling fragments, wrong return-type assumptions, and wrong annotated outputs are review blockers. When in doubt, wrap the snippet in a real class and `javac -cp target/classes` it in a scratch dir OUTSIDE the repo.
8. **ZH purity manual sweep (the automated scans MISS these classes)**: bilingual string literals left in a ZH file, English prose comments inside ZH fences, whole leftover English paragraphs in ZH prose. Sweep both files by hand before gates.
9. **Facade style (batch-4 rule):** newly authored prose and every Quick Start uses the `Opts` static facade. Existing body snippets written as `new RereXxx()` may be converted ONLY when an identical-signature facade method exists (verified list in API context); otherwise KEEP the constructor form — it is valid public API and compiles. Never invent a facade overload.

### Playbook B — per-doc pipeline commands (parameterize `<Name>`; batch = batch4)

**Process ONE doc fully (split → quality pass → gates → commit) before starting the next. Serial execution is a commit-atomicity requirement.**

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
#     docs/en|zh/ prefix) then verify. Links to NOT-yet-migrated legacy docs legitimately
#     keep pointing at legacy files until their batch — fine while the target exists.
python scripts/check_doc_links.py --fix
python scripts/check_doc_links.py                          # 0 unresolved, exit 0
#   expected scan count grows +2 per migrated doc:
#   Task 1 → 38, Task 2 → 40, Task 3a → 42, Task 3b → 44, Task 4 → 46

# 8. compile harness (fix DOC on failure, per Playbook A rule 7)
mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q
#   fallback order: + -Dmaven.compiler.encoding=UTF-8, then mvn compile && surefire:test
#   expect Tests run: 31 BUILD SUCCESS either way

# 8b. book/ + cross-ref flip (register item 9): re-grep ALL 5 batch-4 names every task
#     (book/, root READMEs, tree READMEs, tree docs, remaining legacy files); flip a hit
#     ONLY when the link target is deleted in THIS commit (else leave for its task):
grep -rn 'Optimization-Algorithms\.md\|MCLP-Operations\.md\|MCQP-Operations\.md\|Optimization-Examples\.md\|MCLP-Examples\.md' \
    README.md README.zh-CN.md book/ docs/*.md docs/examples/*.md docs/en docs/zh

# 9. commit (one commit per source doc) — ATOMICITY CHECK first:
git add -- README.md README.zh-CN.md docs/en docs/zh
git diff --cached --name-only
#   MUST contain: D docs/<Name>.md (or D docs/examples/<Name>.md), A exactly that pair's
#   2 files, plus link flips you made (4 READMEs, in-tree indexes, previously-migrated
#   docs touched by --fix, remaining-legacy files you transitionally fixed, book/ if any).
#   If a NOT-yet-committed doc's files appear → STOP, unstage them
#   (`git restore --staged <path>` — safe), then commit.
git commit -m "docs(batch4): migrate <Name> to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

**Two-phase cross-links (batch-3 proven):** when doc A links doc B and B migrates later in the same batch, A's commit keeps the transitional form (valid while B's legacy exists); B's own commit flips A's link to the in-tree form (A gets re-staged in B's commit — expected and correct).

**Legacy-internal dead links:** the sources contain pre-existing dead links that are NOT scanned by the checker (legacy files are excluded). They must NOT survive into tree output — fix them no later than the carrier's own split quality pass (exact instances listed in the file structure section).

### Playbook C — stale-content grep (must be empty on migrated files)

```bash
grep -rn 'HpcGraphExecutor\|AD\.tryHpcExecute\|HpcAutodiff\|Java 21\|column-major\|列主序\|MCLP/README.md\|MCQP/README.md\|DML/README.md' docs/en docs/zh
```

(The 3 remaining `../MCLP/README.md` hits live in legacy files and die with them — but the carriers' tree output must carry a real target, see file-structure notes.)

### File structure (batch 4)

| Source (delete at its commit) | Create | Size (lines) | Fence pairs (measured) |
|-------------------------------|--------|--------------|------------------------|
| `docs/Optimization-Algorithms.md` | `docs/en\|zh/Optimization-Algorithms.md` | 1640 | 50 |
| `docs/examples/Optimization-Examples.md` | `docs/en\|zh/examples/Optimization-Examples.md` | 1745 | 21 |
| `docs/MCLP-Operations.md` | `docs/en\|zh/MCLP-Operations.md` | 282 | 12 |
| `docs/examples/MCLP-Examples.md` | `docs/en\|zh/examples/MCLP-Examples.md` | 413 | 12 |
| `docs/MCQP-Operations.md` | `docs/en\|zh/MCQP-Operations.md` | 176 | 5 |

No images in any of the 5. Total 4256 lines, 100 fence pairs. All 5 ZH-dominant (prose ZH/EN lines measured 314/66, 86/1, 68/16, 25/9, 35/12), ZERO TODO-i18n markers, ZERO `无法拆分` blocks in sources.

**Known broken/stale links inside the sources (measured; must not survive into trees):**

- `docs/MCLP-Operations.md:282` → `../examples/MCLP-Examples.md` (from `docs/` the `../` escapes the tree — wrong even as legacy) — tree form: `examples/MCLP-Examples.md`.
- `docs/MCLP-Operations.md:283` → `../Optimization-Algorithms.md` — same defect; AND its target is deleted at Task 1 → Task 1 must transitionally fix it in the legacy file (→ `en/Optimization-Algorithms.md`) so Task 3a's split inherits the fix and nothing dangles (batch-3 `404e882` precedent).
- `docs/MCQP-Operations.md:176` → `../Optimization-Algorithms.md` — same defect + same Task-1 transitional fix (`en/Optimization-Algorithms.md`).
- `docs/MCQP-Operations.md:169,175` → `../MCLP/README.md` (dead directory, does not exist) — fixed in Task 4 quality pass (tree form `MCLP-Operations.md`, same-dir) before the checker scans it; :169 prose must link the real file.
- `docs/examples/MCLP-Examples.md:413` → `../MCLP/README.md` (dead) — fixed in Task 3b quality pass (tree form `../MCLP-Operations.md`).

**API context (verified against source on disk 2026-10-06 — re-verify, do not assume):**

- **`Opts` facade** (`com.yishape.lab.math.optimize.Opts`) statics: `lbfgs()` / `lbfgs(tol,maxSteps)` / `lbfgs(LBFGSType)` / 4-arg; `owlqn()`; `conjugateGradient()`; `dfp()`; `steepestDescent()`; `onlineAdam()`(+3-arg), `onlineAdamW()`(+4-arg), `onlineRMSprop()`(+2), `onlineSGD()`(**no-arg only**), `onlineAdagrad()`(+1), `onlineAdadelta()`(+1), `onlineLAMB()`(+4); `intLinProgSolver()`, `simplexLinProgSolver()`, `linProgSolver()`(+`LpSolverType`), `interPointLinProgSolver()`; instance fields `mclp` (`MclpWrapper`), `mcqp` (`McqpWrapper`).
- **Factory bodies** (for facade-conversion rule): `lbfgs()` = `new RereLBFGS()`, `conjugateGradient()` = `new RereConjugateGradient()`, `dfp()` = `new RereDFP()`, `steepestDescent()` = `new RereSteepestDescent()`, `onlineSGD()` = `new RereOnlineSGD()` — no-arg forms interchangeable. **`owlqn()` returns `new RustOWLQN()`** (native-accelerated — docs claiming OWL-QN acceleration must match actual behavior). Parameterized constructor snippets like `new RereOnlineSGD(0.1, 0.9, 0.0001)` have NO facade equivalent → KEEP (rule 9).
- **`IOptimizer`**: `OptResult optimize(IVector initX, IObjectiveFunction objFun, IGradientFunction grdFun)`; default overload `optimize(IVector initX, Function<IDiffVector, IDiffVector> lossFun)` (autodiff-friendly — verify the AD-integration section at legacy `Optimization-Algorithms.md:1581` against this).
- **`MclpWrapper` statics** (call via `Opts.mclp.…`): `weightedSumMclp()`(+`double[] weights`), `lexicographicMclp()`(+`int[] priorityOrder`), `goalProgrammingMclp()`(+`goals`, +(goals,weights)), `paretoMclp()`(+`numSamples`), `ahpMclp()`(+`IMatrix comparisonMatrix`), `topsisMclp()`(+`weights`), `interactiveMclp()`(+`RereInteractive.DecisionMakerCallback`), `mclp(MclpSolverType)` / `mclp(String)`.
- **`McqpWrapper` statics** (call via `Opts.mcqp.…`): `weightedSumQp(double[] weights)` — **weights REQUIRED (no no-arg form)**; `lexicographicQp(int[] priorityOrder)`; `goalProgrammingQp(double[] goals, double[] weights)` — **no 1-arg form**; `paretoQp(int numSamples)`; `ahpQp(IMatrix comparisonMatrix)`; `topsisQp(double[] weights)` — **no no-arg form**; `interactiveQp(int maxIterations)`; `solveBiObjective(...)` (verify full signature at `McqpWrapper.java:104` if docs use it). **MCLP vs MCQP overload asymmetries are a prime source of doc-claim errors — check every claimed call.**
- **Results**: `MclpResult`/`McqpResult` share `getSolutions()`, `getObjectiveValues()`, `getIndividualResults()`, `getWeights()`, `getPriorityOrder()`, `getGoals()`, `getSolverType()`, `getSolverName()`, `isConverged()`, `getConvergenceReason()`, `getTotalIterations()`, `getExecutionTimeMs()`, `getIdealPoint()`, `getNadirPoint()`; MCLP adds `getParetoCoverage()`; MCQP adds static `paretoDominates(...)` (+epsilon overload). **`getIndividualResults()` is per-priority — never claim list-length equality with `getSolutions()` (register watch).**
- Sub-packages on disk: `optimize.mclp` (7 solvers incl. `RereWeightedSum/RereLexicographic/RereGoalProgramming/RereParetoOptimal/RereAHP/RereTopsis/RereInteractive`), `optimize.mcqp` (7 `*Qp` solvers), `optimize.newton` (`RereLBFGS/RereConjugateGradient/RereDFP/RereSteepestDescent/RustLBFGS/RustOWLQN` + online family), `optimize.linpg` (simplex/highs/interior-point + `RereIntegerProg`), `optimize.admm.ConsensusAdmm`, `optimize.constraint.LagrangeMultiplierSolver`, plus `IObjectiveFunction`/`IGradientFunction`/`OptResult`/`RereLineSearch`.
- Return-type traps from earlier batches still apply: verify every assignment's target type by hand; reductions return 1-element vectors.

**Known reference targets (links INTO these docs, all must end up flipped):**

- Root `README.md:755,757,758,773,775` and `README.zh-CN.md` same lines → `docs/en|zh/...` forms.
- `docs/en/README.md:37,39,40` (learning path) + `:64,65,66` (files table); `docs/zh/README.md:33,35,36` + `:60,61,62` → in-tree forms (`Optimization-Algorithms.md`, `examples/Optimization-Examples.md`, …).
- Migrated tree docs linking `Optimization-Algorithms` (1 line each, `../Optimization-Algorithms.md` → `Optimization-Algorithms.md`): `docs/en|zh/{DML-Operations,Machine-Learning,Matrix-Operations,Sparse-Operations,Vector-Operations}.md` (10 files).
- Tree example docs: ZERO refs to the batch-4 names (measured) — nothing to flip there.
- `book/`: ZERO refs to the 5 names (measured) — re-grep every task anyway (item 9).
- Cross-links AMONG the 5 sources (flipped to in-tree as each migrates): MCLP-Operations → `examples/MCLP-Examples.md` + Optimization-Algorithms; MCQP-Operations → MCLP-Operations (+ prose ref :169) + Optimization-Algorithms; MCLP-Examples → topic + (check during pass) Optimization-Examples.

Links to not-yet-migrated docs (batch 5+: `../Signal-Processing.md`, `../Time-Series-Analysis.md`, `../Audio-Operations.md`, `../Visualization-Plotting.md`, `../Autodiff-Reference.md`, …) keep pointing at legacy files until their batch — correct, do not flip.

---

## Tasks

### Task 0: Pre-flight

**Files:** none

- [ ] **Step 1: Confirm the harness is still green before touching anything**

```bash
python scripts/split_bilingual_docs.py --self-test          # 61/61 passed
python scripts/check_doc_links.py --self-test               # self-test failures: 0
python scripts/check_doc_template.py --self-test            # 7/7 passed
python scripts/han_purity_scan.py --self-test               # failures: 0
python scripts/zh_fence_comment_scan.py --self-test         # failures: 0 (13 cases)
python scripts/check_doc_links.py                           # scanned 36 file(s): 0 fixed, 0 unresolved
git status --short | wc -l                                  # ~330 pre-existing WIP files — untouched by us
git log --oneline -3                                        # batch-3 chain intact, tip 7b6f28e
ls docs/*.md | wc -l                                        # 14; docs/examples/*.md → 7
```
Any deviation → STOP and report (do not "fix" pre-existing drift silently). No commit (Task 0 creates nothing).

---

### Task 1: Optimization-Algorithms (topic, 1640 lines)

**Files:**
- Delete: `docs/Optimization-Algorithms.md`
- Create: `docs/en/Optimization-Algorithms.md`, `docs/zh/Optimization-Algorithms.md`
- Possibly touch (link flips): `README.md`, `README.zh-CN.md`, `docs/en/README.md`, `docs/zh/README.md`, the 10 tree docs listed above, `docs/MCLP-Operations.md:283`, `docs/MCQP-Operations.md:176` (transitional fixes — target deleted this commit)

- [ ] **Step 1:** Run Playbook B steps 1–2 (split + quality pass per Playbook A). Watch: 1640 lines is the largest topic doc since Machine-Learning — the quality pass is the long pole. Legacy sections `核心接口`(:79) / `主要算法`(:298) / `高级特性`(:1328) / `自动微分集成`(:1581) / `FAQ`(:1597) all carry API claims → Playbook A rule 7 hand-verification. Add TOC, ensure `## 快速上手` exists (it does — verify EN `## Quick Start`), add `## Examples` section linking `examples/Optimization-Examples.md`.
- [ ] **Step 2:** Playbook B steps 3–8 (template → parity → purity → markers → links --fix + verify → mvn). Link count must reach **38**.
- [ ] **Step 3:** Playbook B step 8b — re-grep the 5 names. Flip in THIS commit: root READMEs (5 lines each), tree READMEs (:37-40/:64-66 en, :33-36/:60-62 zh), the 10 tree docs, AND transitionally fix `docs/MCLP-Operations.md:283` + `docs/MCQP-Operations.md:176` → `en/Optimization-Algorithms.md` (batch-3 `404e882` precedent: legacy carrier of a link whose target dies now gets a truthful transitional target so its own later split inherits the fix). Do NOT fix the `../MCLP/README.md` dead links here (not broken by this commit; owned by Tasks 3b/4).
- [ ] **Step 4:** Playbook B step 9 — atomicity check (`git diff --cached --name-only` must show: `D docs/Optimization-Algorithms.md`, the 2 new tree files, READMEs/tree-docs/legacy-carrier fixes you made — and NOTHING else), then commit `docs(batch4): migrate Optimization-Algorithms to en/zh trees`.

---

### Task 2: Optimization-Examples (examples, 1745 lines)

**Files:**
- Delete: `docs/examples/Optimization-Examples.md`
- Create: `docs/en/examples/Optimization-Examples.md`, `docs/zh/examples/Optimization-Examples.md`
- Possibly touch: 4 READMEs, `docs/MCLP-Operations.md` / `docs/examples/MCLP-Examples.md` if they link this file (check via step 8b grep — flip only if hit exists and target dies now), plus Task-1's forward links from the topic doc (`docs/en|zh/Optimization-Algorithms.md` Examples/See-Also → `examples/Optimization-Examples.md` two-phase flip)

- [ ] **Step 1:** Playbook B steps 1–2. Watch: 1745 lines, 21 fences — sections 基础(:7)/高级(:392)/自动微分(:1553)/线搜索(:1616)/总结(:1678). Quick Start + See Also must be ADDED (absent in source). AD-integration snippets (:1553) hand-verified against `IOptimizer.optimize(lossFun)` default overload. Facade rule 9 applies — many `new RereXxx()` sites: convert only no-arg equivalents (list in API context), keep parameterized constructors.
- [ ] **Step 2:** Playbook B steps 3–8; link count **40**.
- [ ] **Step 3:** step 8b flips (incl. the topic doc's two-phase link to this file).
- [ ] **Step 4:** step 9 atomicity check → commit `docs(batch4): migrate Optimization-Examples to en/zh trees`.

---

### Task 3: MCLP-Operations + MCLP-Examples (282 + 413 lines — one task, two serial commits)

**Files:**
- Delete: `docs/MCLP-Operations.md`, then `docs/examples/MCLP-Examples.md`
- Create: the 4 tree files
- Possibly touch: 4 READMEs, `docs/MCQP-Operations.md:169,175` (transitional fix after 3a: dead `../MCLP/README.md` gained a real target `en/MCLP-Operations.md` this commit), `docs/en|zh/Optimization-Algorithms.md` (two-phase flips), `docs/examples/MCLP-Examples.md` back-links

**3a — MCLP-Operations:**
- [ ] Playbook B steps 1–2 (split → quality). Watch: `快速上手` ABSENT → add; TOC absent → add; `相关文档/Related Documents` → EN `## See Also`; broken `:282,:283` links → tree forms (the :283 transitional fix from Task 1 comes through the split — verify); add `## Examples` linking `examples/MCLP-Examples.md`.
- [ ] Steps 3–8; link count **42**. Step 8b: after this commit `MCQP-Operations.md:169,175` may transitionally point at `en/MCLP-Operations.md` (real target now exists; dead-dir links may be fixed opportunistically here or in Task 4 — MUST be gone before Task 4's split).
- [ ] Step 9 atomicity → commit `docs(batch4): migrate MCLP-Operations to en/zh trees`.

**3b — MCLP-Examples:**
- [ ] Playbook B steps 1–2. Watch: `快速上手` ABSENT → add; TOC absent → add; `相关文档:411-413` carries dead `../MCLP/README.md:413` → tree form `../MCLP-Operations.md` (MUST be fixed here — checker scans tree output); `:321-326` `solutions.size()` snippets hand-verified.
- [ ] Steps 3–8; link count **44**. Step 8b: flip `MCLP-Operations`'s forward link to `examples/MCLP-Examples.md` (two-phase).
- [ ] Step 9 atomicity → commit `docs(batch4): migrate MCLP-Examples to en/zh trees`.

---

### Task 4: MCQP-Operations (topic, 176 lines — no example doc by design)

**Files:**
- Delete: `docs/MCQP-Operations.md`
- Create: `docs/en/MCQP-Operations.md`, `docs/zh/MCQP-Operations.md`
- Possibly touch: 4 READMEs, `docs/en|zh/MCLP-Operations.md` (two-phase), `docs/en|zh/Optimization-Algorithms.md`

- [ ] Playbook B steps 1–2. Watch: `快速使用:87` → `## Quick Start`/`## 快速上手`; TOC absent → add; dead `../MCLP/README.md:169,175` → `MCLP-Operations.md` (same-dir tree form; :169 is prose "参见 … 的「算法选择指南」" — link the real file, keep the section reference truthful after checking where 选型指南 actually lives in the migrated MCLP doc); `:176` transitional fix from Task 1 comes through the split — verify; `与 MCLP 的关系:152` + overload-asymmetry claims (API context) hand-verified; add `## Examples` — MCQP has NO example doc (design §4): link it to `../MCLP-Examples.md` or the MCLP topic honestly, or state where worked examples live — do NOT invent an `MCQP-Examples.md` target (never invent links).
- [ ] Steps 3–8; link count **46**. Step 8b flips.
- [ ] Step 9 atomicity → commit `docs(batch4): migrate MCQP-Operations to en/zh trees`.

---

### Task 5: Batch-4 acceptance

**Files:** none new — verification only, plus any fixes it surfaces (commit only if changes appear).

- [ ] **Step 1: Structure & deletion gates**

```bash
ls docs/*.md | wc -l              # 14 - 3 = 11   (batch 4 deletes 3 TOP-LEVEL files)
ls docs/examples/*.md | wc -l     # 7 - 2 = 5
diff <(cd docs/en && find . -name '*.md' | sort) <(cd docs/zh && find . -name '*.md' | sort)   # empty
test ! -f docs/Optimization-Algorithms.md && test ! -f docs/MCLP-Operations.md && test ! -f docs/MCQP-Operations.md && test ! -f docs/examples/Optimization-Examples.md && test ! -f docs/examples/MCLP-Examples.md && echo LEGACY_GONE
```
Expected: `11`, `5`, empty diff, `LEGACY_GONE`. (Measured 2026-10-06 per register item 25 — report actuals.)

- [ ] **Step 2: Template + markers + purity + stale**

```bash
find docs/en docs/zh -name '*.md' ! -name 'README.md' | sort | xargs python scripts/check_doc_template.py
# expected: checked 42 markdown file(s): 0 problem(s), exit 0  — content files only
grep -rn "TODO-i18n" docs/en docs/zh                            # empty
python scripts/han_purity_scan.py docs/en                       # only switcher + string-literal Han
python scripts/zh_fence_comment_scan.py docs/zh                 # exit 0
grep -rn 'HpcGraphExecutor\|AD\.tryHpcExecute\|HpcAutodiff\|Java 21\|column-major\|列主序\|MCLP/README.md\|MCQP/README.md\|DML/README.md' docs/en docs/zh   # empty
```

- [ ] **Step 3: Parity all 21 pairs**

```bash
for p in Vector-Operations Matrix-Operations Math-Utilities Complex-Operations Sparse-Operations DataFrame-Operations Statistics-Operations Machine-Learning DML-Operations Optimization-Algorithms MCLP-Operations MCQP-Operations; do python scripts/split_bilingual_docs.py --parity docs/en/$p.md docs/zh/$p.md || echo "FAIL $p"; done
for p in Vector-Examples Matrix-Examples Math-Utilities-Examples DataFrame-Examples Statistics-Examples Machine-Learning-Examples DML-Examples Optimization-Examples MCLP-Examples; do python scripts/split_bilingual_docs.py --parity docs/en/examples/$p.md docs/zh/examples/$p.md || echo "FAIL $p"; done
```
Expected: 21× `PARITY_OK`, no FAIL lines (12 topic + 9 examples).

- [ ] **Step 4: Links + index flips**

```bash
python scripts/check_doc_links.py --fix
python scripts/check_doc_links.py    # expect scanned 46 file(s): 0 fixed, 0 unresolved (2 roots + 22 en + 22 zh)
# legacy-form check — SCOPED (register item 17b: ../X.md FROM docs/{en,zh}/examples/ is VALID in-tree):
grep -rn '\.\./Optimization-Algorithms\.md\|\.\./MCLP-Operations\.md\|\.\./MCQP-Operations\.md' README.md README.zh-CN.md docs/en/*.md docs/zh/*.md   # topic-level incl tree READMEs: expect empty
grep -rn '\.\./examples/Optimization-Examples\.md\|\.\./examples/MCLP-Examples\.md' README.md README.zh-CN.md docs/en/*.md docs/zh/*.md             # expect empty
grep -rn 'docs/Optimization-Algorithms\.md\|docs/MCLP-Operations\.md\|docs/MCQP-Operations\.md\|docs/examples/Optimization-Examples\.md\|docs/examples/MCLP-Examples\.md' README.md README.zh-CN.md book/   # empty — all flipped
```
Note: links to NOT-yet-migrated docs (e.g. `../Signal-Processing.md`) remaining — that is correct.

- [ ] **Step 5: Compile harness**

```bash
mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q
# fallbacks in order: + -Dmaven.compiler.encoding=UTF-8 (pre-existing WIP GpuConfig.java:101), then
# mvn compile -q && mvn surefire:test -Dtest='...'
```
Expected: BUILD SUCCESS, `Tests run: 31`. Fix doc examples on failure (Playbook A rule 7).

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
git commit -m "docs(batch4): acceptance fixes for Optimization docs

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```
If steps 1–6 produced NO changes, commit nothing and say so.

---

## After batch 4

1. Two-stage reviews were per-task; capstone review for the WHOLE batch (fresh agent, seam checks: atomicity per commit, no WIP contamination, fix-survival, register dispositions, plan-deviation evaluation including the measured numbers, batch consistency, nothing dangling).
2. Update register (`memory/batch0-bilingual-docs-deferred-register.md`): mark batch-4 closed; dispose batch-4 items; add new carry-forwards/observations.
3. Then batch 5 per design §4 — plan auto-written per standing authorization (2026-10-05: 「后续批次直接自动开写，别再问我」), no user confirmation.
