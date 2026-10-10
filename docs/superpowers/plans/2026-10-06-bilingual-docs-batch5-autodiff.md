# Batch 5 (Autodiff) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Each task must be dispatched with its own text PLUS the Playbook sections it references (A/B/C) pasted inline — subagents never read this file.

**Goal:** Migrate batch-5 autodiff docs (`Autodiff-Reference`, `op_schema` + `Autodiff-Examples`) from `docs/*.md` into the `docs/en/` + `docs/zh/` mirror trees with quality passes, purging HPC DL-裁撤 residues (design §4 row 5 focus), deleting each legacy file in the same commit that lands its bilingual pair; retarget the auto-generated `op_schema.md` codegen chain; then batch acceptance.

**Architecture:** Same pipeline as batches 1–4 (`...batch1-core-types.md` … `...batch4-optimization.md` — all executed and capstone-approved): split → quality-pass EN (authority) → proofread ZH from finished EN → gates → legacy `git rm` in the same commit → one commit per source doc. Batch 5 adds one unique wrinkle: **`op_schema.md` is AUTO-GENERATED** (`DocGenerator` + `DocGeneratorTest` + CI `schema-check.yml` all hard-code `docs/op_schema.md`) and is NOT a mixed doc — it gets a special no-split task with a retarget commit (adjudicated design deviation: design §4 row 5 includes op_schema but never addressed its codegen chain).

**Tech Stack:** Python 3 stdlib scripts (`scripts/`), JUnit 5 doc-example compile harness (`src/test/java/com/yishape/lab/docs/`), Maven, git-bash on Windows.

---

## Context you need (read before any task)

### Tooling inventory (green at batch-4 acceptance 2026-10-06; controller-measured)

| Tool | Command | Green value |
|------|---------|-------------|
| Splitter | `python scripts/split_bilingual_docs.py INPUT.md --en-out EN.md --zh-out ZH.md` | `--self-test` → `61/61 passed` |
| Link checker | `python scripts/check_doc_links.py [--fix]` | `--self-test` → `self-test failures: 0`; surface run → `scanned 46 file(s): 0 fixed, 0 unresolved` (grows +2 per migrated doc: T1 → 48, T2 → 50, T3a → 51, T3b → **52** = 2 roots + 25 en + 25 zh) |
| Template checker | `python scripts/check_doc_template.py PATH...` | `--self-test` → `7/7 passed`. **Run ONLY on content files — never tree READMEs, NEVER `op_schema.md` (auto-generated structure, see Task 3 adjudication)**. Acceptance command: `find docs/en docs/zh -name '*.md' ! -name 'README.md' ! -name 'op_schema.md'` → **46** content files (42 + Reference pair + Examples pair) |
| Parity | `python scripts/split_bilingual_docs.py --parity A B` | exit 0; fences + `](target)` counts. Progression: 21 → 22 (T1) → 23 (T2) → **24** pairs (T3) at acceptance |
| Han purity | `python scripts/han_purity_scan.py PATH...` | `--self-test` → 10 cases |
| ZH fence comments | `python scripts/zh_fence_comment_scan.py PATH...` | `--self-test` → 13 cases |
| Compile harness | `mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q` | `Tests run: 31` BUILD SUCCESS. **Fallback order (register item 26):** (1) plain first; (2) `+ -Dmaven.compiler.encoding=UTF-8`; (3) `mvn compile -q && mvn surefire:test -Dtest='...'` (uses pre-existing `target/test-classes`). WIP moves — record which fallback was used |
| Codegen sync | `mvn test -Dtest=DocGeneratorTest` | **4 tests** — Task 3 only; same fallback order (uses pre-compiled `DocGeneratorTest.class`) |
| CJK greps | Python fallback when shell grep misbehaves on CJK patterns | — |

Split report lands at `target/doc-split-report/<en-out-name>.report.md`. Split is deterministic and **overwrites its outputs — never re-run the splitter after the quality pass**.

**Surefire limitation (batch-1 lesson):** surefire does NOT surface `TestReporter.publishEntry` output. To report snippet counts, run `DocSnippetExtractor.scanFile` in a scratch class OUTSIDE the repo.

### The five TODO-i18n marker shapes (every one must be resolved in quality pass)

1. `> **TODO-i18n:** … original below:` blockquote (missing counterpart paragraph / list-tail / description)
2. inline `**TODO-i18n:** …` prefix inside list items
3. code-comment rewrite: `// TODO-i18n: …`, `# TODO-i18n: …`, `/** TODO-i18n: … */` → replace comment body with the translation
4. `<!-- TODO-i18n: translate this table -->` before unsplit tables
5. `## [TODO-i18n] …` heading rewrite for untranslated titles

(All 3 batch-5 sources contain ZERO markers and ZERO `无法拆分` blocks — verified at plan time — but the split may generate them; enumerate from the split report.)

### Standing rulings carried forward

- **String literals (register item 24):** data-bearing literals (labels compared/counted/looked-up, paths, map keys, op tags, table counts) must be byte-identical EN==ZH; pure println/presentation labels MAY be translated (`"HPC 执行: "`-style presentation output is presentation — but see HPC purge below, that specific fence gets rewritten anyway).
- **Anchors are hand-verified per tree** — `check_doc_links.py` validates files, NOT anchors. Every `#anchor` must be checked against the actual heading in THAT tree (ZH headings change on split: `## 概述 / Overview` → EN `## Overview` / ZH `## 概述`).
- **Plan numbers are measured (register item 25)** — every count below was measured by the controller on 2026-10-06 at tip `42629ad`; subagents re-measure and report actuals, never assume.
- **EN/ZH string-literal parity gates (N7):** fence-internal `](target)` shapes identical between trees; `--parity` counts them.

### Deferred-register dispositions for this batch

- **Register item 9 (book/ rule):** preliminary grep of all 3 batch-5 names in `book/` → ZERO hits (measured). Re-grep all 3 names in `book/` every task anyway; flip only when the target is deleted in THAT commit.
- **Register items 14 (batch-1) / 17 (batch-2) / 24–26 (batch-3):** process lessons, baked into Playbooks A/B/C below.
- **Register item 8 extension:** the template checker's "content files only" boundary now additionally excludes `op_schema.md` (auto-generated; no TOC/Quick Start/See Also possible without changing the generator's output format — adjudicated, documented in Task 3).
- **Register items 18–23, 27–37 (src observations from batches 3–4):** none concern autodiff facade docs — NOT this batch; they stay dedicated-src items.
- Items 1–5, 6 (plot-gallery → batch 7), 10–16 → tools/watch/owning batches.
- **batch-2 cosmetic drift rule:** do NOT retrofit earlier batches; this batch applies its OWN consistent style.

### Playbook A — quality-pass rules (applies to every migrated file)

1. **EN is the authority.** Fix structure/content in the EN version first; then proofread the ZH version **against the finished EN version** (not merely against the split draft). ZH must read as native Chinese prose — no leftover English paragraphs (design §6 语言纯度), no translationese where avoidable.
2. **Resolve every TODO-i18n marker** (all five shapes above). End state of `grep -rn "TODO-i18n" docs/en/<Name>.md docs/zh/<Name>.md` is empty.
3. **Template** (design §2), two tiers:
   - **Scripted** (checker green required): switcher line in the correct language form, `## Table of Contents` / `## 目录`, `## Quick Start` / `## 快速上手`, `## See Also` / `## 相关文档`.
   - **Quality-pass owned** (judgment; reviewers verify): single-language H1; switcher line **directly under H1** (`**English** | [简体中文](../zh/<same-name>)` in EN, mirrored in ZH; examples use `../../zh/examples/<same-name>`); one-line positioning sentence naming the facade (`AD` for both topic docs); Quick Start body is a **complete runnable class** (imports + `public class` + `main`); free-form core sections; `## Examples` / `## 示例` section in TOPIC docs linking `examples/Autodiff-Examples.md`, and the example doc links back to its topic guide; `## See Also` / `## 相关文档` links meaningful up/downstream docs. For the example doc, Quick Start = the smallest complete example in the file.
   - **Heading renames the split will NOT get right on its own:** NONE of the 3 sources has TOC / Quick Start / See Also — the split output will lack all of them; quality pass ADDS TOC + Quick Start + See Also to BOTH trees (real anchors hand-checked), plus an `## Examples` section in Autodiff-Reference. Mixed headings (`## 概述 / Overview`) split correctly into single-language headings — verify.
4. **Code comments follow file language**: EN files English comments, ZH files Chinese comments. Code identifiers, API names, math symbols, string literals stay untranslated.
5. **Stale content must not survive — this batch's PRIMARY content work (design §4 row 5: 删除 HPC DL 裁撤残留)** is enumerated in "HPC purge list" below. Also fix in-pass: broken links, wrong years, competitor-library names, `Java 21`→`Java 25`.
6. **N7 watch**: comment translation must keep fence-internal `](target)` shapes identical between trees. If a pair fails `--parity`, diff the link shapes; fix real asymmetry, never pad.
7. **Compile errors are alarms**: `DocExampleCompileTest` failures are API-drift clues. Per CLAUDE.md §7f three-phase: find root cause, fix the **documentation example**, never the library code. **The compile harness only compiles complete classes — fragment fences are API-checked by hand**: before the gate step, verify EVERY snippet (fragment or complete) against the real API signatures (read the facade/impl sources), and recompute every numeric claim in comments (`// ≈0.975` style — use `≈` for float results). Non-compiling fragments, wrong return-type assumptions, and wrong annotated outputs are review blockers. When in doubt, wrap the snippet in a real class and `javac -cp target/classes` it in a scratch dir OUTSIDE the repo.
8. **ZH purity manual sweep (the automated scans MISS these classes)**: bilingual string literals left in a ZH file, English prose comments inside ZH fences, whole leftover English paragraphs in ZH prose. Sweep both files by hand before gates.
9. **Facade style:** newly authored prose and every Quick Start uses the `AD` static facade (`AD.vector`, `AD.tensor`, `AD.custom`, …) — CLAUDE.md: 外部调用一律使用 `Linalg`/`AD` 等静态工厂，禁止 `new RereXXX()`. Existing snippets written as `new RereDiffVector()`/`new RereDiffTensor(...)` may be converted ONLY when an identical-signature `AD.*` factory exists (verify against `AD.java`); otherwise KEEP the constructor form. Never invent a facade overload.

### HPC purge list (batch-5 focus; measured sites — the quality pass MUST rewrite these, not merely avoid reintroducing them)

| Site | Content | Required action |
|------|---------|-----------------|
| `Autodiff-Reference.md:24` | graph 子包 list contains `HpcGraphExecutor` | Drop `HpcGraphExecutor` (class deleted 2026-10-01). Current package files: `GpuGraphExecutor, GraphExporter, GraphOptimizer, GraphRenderer, GraphOpSchema, GraphOpSchemaValidator, ExportShapeValidator, NativeGraphResult, NativeGraphValidator, NativeStrictMode, ScalarParamEncoding, TensorGraphExporter, TensorGraphOptimizer` (measured) — list a truthful subset |
| `Autodiff-Reference.md:165` | API-table row ``AD.tryHpcExecute(IDiffVector)`` | Delete the row — method removed (CLAUDE.md §2a: `AD.tryHpcExecute`/`HpcGraphExecutor`/`HpcAutodiff` 已删除) |
| `Autodiff-Reference.md:415` | 「HPC 桥接：…（`tryGpuExecute`/`tryHpcExecute`）→ Rust 执行（28 种算子支持）…」 | Rewrite: GPU path only (`AD.tryGpuExecute` — verified exists at `AD.java:858/:870`), fallback Java SIMD → SISD (DL/AD 回退链 GPU → SIMD → SISD per CLAUDE.md §4a). The "28 种算子" count is a stale numeric claim — verify against current `GraphOpSchema`/GPU SUPPORTED_OPS or reword without the number |
| `Autodiff-Examples.md:794-796` | fence lines `boolean hpcOk = AD.tryHpcExecute(y);` + print | Rewrite the snippet to the GPU path (`AD.tryGpuExecute`) or remove the HPC lines — fence must compile (it is inside `图工具示例 / Graph Tools Example`) |
| `op_schema.md` (20 `HPC` hits) | `HPC-supported` summary row + HPC column, registry-derived | **DO NOT hand-edit** (auto-generated). The matrix mirrors `OpRegistry` as-is; if the registry itself is stale post-裁撤 that is a src-side question — controller registers an observation, the doc follows the generator |

Extended stale grep (Playbook C, batch-5 form — note `tryHpcExecute` WITHOUT the `AD\.` prefix so `:415`-style prose is caught):

```bash
grep -rn 'HpcGraphExecutor\|tryHpcExecute\|HpcAutodiff\|Java 21\|column-major\|列主序\|MCLP/README.md\|MCQP/README.md\|DML/README.md' docs/en docs/zh
```

(Retained and legitimate: traditional-optimization HPC (`HpcOptimizers`, `RustOWLQN`), `tryGpuExecute`, and op_schema's registry-derived HPC column.)

### Playbook B — per-doc pipeline commands (parameterize `<Name>`; batch = batch5)

**Process ONE doc fully (split → quality pass → gates → commit) before starting the next. Serial execution is a commit-atomicity requirement.**

```bash
# 1. split (deterministic; overwrites drafts — NEVER re-run after the quality pass)
python scripts/split_bilingual_docs.py docs/<Name>.md --en-out docs/en/<Name>.md --zh-out docs/zh/<Name>.md
# examples variant: docs/examples/<Name>.md -> docs/en/examples/<Name>.md, docs/zh/examples/<Name>.md
# op_schema: DO NOT SPLIT (not a mixed doc — Task 3 special handling)

# 2. quality-pass both trees per Playbook A (report at target/doc-split-report/<Name>.report.md;
#    read it first — enumerate every marker and 无法拆分 block)

# 3. template check (content file only — NEVER tree READMEs, NEVER op_schema)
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
#   T1 → 48, T2 → 50, T3a → 51, T3b → 52

# 8. compile harness (fix DOC on failure, per Playbook A rule 7)
mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q
#   fallback order: + -Dmaven.compiler.encoding=UTF-8, then mvn compile && surefire:test
#   expect Tests run: 31 BUILD SUCCESS either way

# 8b. book/ + cross-ref flip (register item 9): re-grep ALL 3 batch-5 names every task
#     (book/, root READMEs, tree READMEs, tree docs, remaining legacy files); flip a hit
#     ONLY when the link target is deleted in THIS commit (else leave for its task):
grep -rn 'Autodiff-Reference\.md\|op_schema\.md\|Autodiff-Examples\.md' \
    README.md README.zh-CN.md book/ docs/*.md docs/examples/*.md docs/en docs/zh

# 9. commit (one commit per source doc) — ATOMICITY CHECK first:
git add -- README.md README.zh-CN.md docs/en docs/zh
git diff --cached --name-only
#   MUST contain: D docs/<Name>.md (or D docs/examples/<Name>.md), A exactly that pair's
#   2 files, plus link flips you made (4 READMEs, in-tree indexes, previously-migrated
#   tree docs touched by --fix). If a NOT-yet-committed doc's files appear → STOP,
#   unstage them (`git restore --staged <path>` — safe), then commit.
git commit -m "docs(batch5): migrate <Name> to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

**Two-phase cross-links (batch-3 proven):** when doc A links doc B and B migrates later in the same batch, A's commit keeps the transitional form (valid while B's legacy exists); B's own commit flips A's link to the in-tree form (A gets re-staged in B's commit — expected and correct).

**Links to not-yet-migrated docs** (`../Signal-Processing.md`, `../Time-Series-Analysis.md`, `../Audio-Operations.md`, `../Visualization-Plotting.md`, `../YSD-Model-Serialization.md`, …) keep pointing at legacy files until their batch — correct, do not flip.

### Playbook C — stale-content grep (must be empty on migrated files)

```bash
grep -rn 'HpcGraphExecutor\|tryHpcExecute\|HpcAutodiff\|Java 21\|column-major\|列主序\|MCLP/README.md\|MCQP/README.md\|DML/README.md' docs/en docs/zh
```

### File structure (batch 5)

| Source (delete at its commit) | Create | Size (lines) | Fence pairs | Links in source |
|-------------------------------|--------|--------------|-------------|-----------------|
| `docs/Autodiff-Reference.md` | `docs/en\|zh/Autodiff-Reference.md` | 420 | 10 | 0 |
| `docs/examples/Autodiff-Examples.md` | `docs/en\|zh/examples/Autodiff-Examples.md` | 891 | 26 | 0 |
| `docs/op_schema.md` | `docs/en\|zh/op_schema.md` (NO split — see Task 3) | 245 | 0 | 0 |

Total 1556 lines, 36 fence pairs. ZERO images. ZERO TODO-i18n markers, ZERO `无法拆分` blocks (measured). Both mixed docs are `中文 / English`-heading paired; op_schema is pure-English generated content.

**Heading inventory (measured):**

- `Autodiff-Reference.md`: 1 h1 + 12 h2 (`概述/Overview`, `核心接口层次`, `核心概念`, `AD 门面完整方法列表`, `MixedMode`, `IDiffVector`, `IDiffMatrix`, `IDiffSparseMatrix`, `IDiffComplex`, `IDiffTensor`, `与优化器配合`, `性能特性`) + h3s under the facade/concepts sections. NO TOC/Quick Start/See Also.
- `Autodiff-Examples.md`: 1 h1 + 20 h2 (`概述` … `图工具示例:770` … `在线学习 + Autodiff:823` … `总结:870`). NO TOC/Quick Start/See Also.
- `op_schema.md`: 1 h1 + 4 h2 (`Summary`, `Operation Matrix`, `Fusion Patterns`, `Backend Coverage`) + 17 h3 (Binary, Binary scalar, Unary, Activation, Reduce, Linalg, View, Random, Normalization, Dl, Attention, Ssm, Embedding, Loss, Graph, `{unary}{Reduce}` pattern, Compound specials). Banner: `AUTO-GENERATED from OpRegistry.ALL_OPS … CI rejects an out-of-sync doc`.

**HPC purge sites:** see the purge list above (Reference :24/:165/:415, Examples :794-796, op_schema registry-derived — do not touch).

**API context (verified against source on disk 2026-10-06 — re-verify, do not assume):**

- **`AD` facade** (`com.yishape.lab.math.autodiff.AD`): `tryGpuExecute(IDiffVector)`/`(IDiffTensor)` exist (`AD.java:858/:870`); **NO `tryHpcExecute` anywhere in AD.java** (removed with HPC DL 裁撤); `dumpGraphJson(...)` exists (`:830/:843`); backend probe is GPU-first (`:884/:894`); `:1219/:1251` call `tryGpuExecute` in execution paths. The full method table at Reference `:53-186` (变量工厂/自定义操作/高阶微分/融合/checkpoint/Neural ODE/前向模式/VJP/vmap/图工具/梯度校验/优化器集成) must be hand-verified row-by-row against `AD.java` at HEAD (CLAUDE.md §2a is the facade authority; watch for rows the 裁撤 deleted).
- **MixedMode** (CLAUDE.md §2b): `hvp`, `jvp`, `hessian`, `jacobianFull` — verify signatures in `MixedMode.java`.
- **Interfaces**: `IDiffVector` / `IDiffMatrix` / `IDiffSparseMatrix` / `IDiffComplex` / `IDiffTensor` — every method listed in the Reference interface sections must exist with the shown signature (fragments are NOT compiled — hand-check each).
- **graph package** current files listed in the purge table; `GpuGraphExecutor.executeWithGpuFallback(loss, inputs)` is the GPU entry (JSON `{"loss":…,"grads":[…]}` format — verify any documented protocol details).
- **op_schema codegen chain (Task 3):**
  - `DocGenerator.java:34` — `OP_SCHEMA_MD = PROJECT_ROOT.resolve("docs/op_schema.md")` (the ONLY write target; Javadoc `:16,:20,:38` + printlns `:44,:46` mention the path).
  - `DocGeneratorTest.java:22-23` — `Paths.get("docs/op_schema.md")`; 4 tests, all call `DocGenerator.generate()` (idempotent — writes only on change) then read the file: exists / every registry tag present / expected sections / summary counts match `OpRegistry`.
  - `.github/workflows/schema-check.yml:34-38` — CI runs full `CodegenTool` then `git diff --exit-code` over `GraphOpSchema.java` and `docs/op_schema.md` (also regenerates `GraphOpSchema.java` — untouched by our retarget).
  - `src/main/resources/.../ops.yaml:7` comment mentions the bare name `op_schema.md` — no path, leave as-is.
  - **Adjudicated handling:** retarget all three path sites to `docs/en/op_schema.md`; EN tree file = byte-identical generator output (ZERO hand edits — any edit is wiped by the next regen and fails CI); ZH tree file = hand-translated snapshot with a sync banner; both trees EXEMPT from the template checker (extension of register item 8); ZH must stay at 0 `](target)` links (banner uses a backticked path, not a markdown link) to keep `--parity` at 0/0.

**Known reference targets (links INTO these docs, all must end up flipped — measured):**

- Root `README.md:756` (Reference) `:774` (Examples) and `README.zh-CN.md` same lines → `docs/en|zh/...` / `docs/zh|zh/...` forms (each root flips only its own language).
- `docs/en/README.md:38` (ONE line holds BOTH Reference `../Autodiff-Reference.md` + Examples `../examples/Autodiff-Examples.md`), `:67` (Reference), `:76` (op_schema); `docs/zh/README.md:34` (both), `:63` (Reference), `:72` (op_schema) → in-tree forms after each target migrates (two-phase on :38/:34).
- Migrated tree docs linking Reference (1 line each, `../Autodiff-Reference.md` → `Autodiff-Reference.md`): `docs/en/Complex-Operations.md:307`, `docs/zh/Complex-Operations.md:299`, `docs/en/Machine-Learning.md:1175`, `docs/zh/Machine-Learning.md:1143`, `docs/en/Optimization-Algorithms.md:1615` (prose) + `:1672` (See Also), `docs/zh/Optimization-Algorithms.md:1615` + `:1672`, `docs/en/Sparse-Operations.md:524`, `docs/zh/Sparse-Operations.md:514`.
- `book/`: ZERO refs to the 3 names (measured) — re-grep every task anyway (item 9).
- `promotion/` (gitignored, item 17a): not scanned, opportunistic only, never blocks.
- Cross-links AMONG the 3 sources: NONE exist in the legacy files (all 3 have 0 links) — any Reference↔Examples cross-links are NEW text authored during quality passes (See Also / Examples sections), written directly in final in-tree form (no two-phase needed).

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
python scripts/check_doc_links.py                           # scanned 46 file(s): 0 fixed, 0 unresolved
git status --short | wc -l                                  # ~330 pre-existing WIP files — untouched by us
git log --oneline -3                                        # batch-4 chain intact, tip 42629ad
ls docs/*.md | wc -l                                        # 11; docs/examples/*.md → 5
grep -rn 'Autodiff-Reference\.md\|op_schema\.md\|Autodiff-Examples\.md' book/   # expect empty
```

Any deviation → STOP and report (do not "fix" pre-existing drift silently). No commit (Task 0 creates nothing).

---

### Task 1: Autodiff-Reference (topic, 420 lines — includes the HPC purge)

**Files:**
- Delete: `docs/Autodiff-Reference.md`
- Create: `docs/en/Autodiff-Reference.md`, `docs/zh/Autodiff-Reference.md`
- Link flips (all targets that die THIS commit): `README.md:756`, `README.zh-CN.md:756`, `docs/en/README.md:38` (Reference half only — leave `../examples/Autodiff-Examples.md` transitional), `:67`; `docs/zh/README.md:34` (Reference half), `:63`; `docs/en/Complex-Operations.md:307`, `docs/zh/Complex-Operations.md:299`, `docs/en/Machine-Learning.md:1175`, `docs/zh/Machine-Learning.md:1143`, `docs/en/Optimization-Algorithms.md:1615,:1672`, `docs/zh/Optimization-Algorithms.md:1615,:1672`, `docs/en/Sparse-Operations.md:524`, `docs/zh/Sparse-Operations.md:514`

- [ ] **Step 1:** Playbook B steps 1–2 (split + quality pass per Playbook A). Watch:
  - **HPC purge list applies in full** (`:24`, `:165`, `:415`) — this is the design-mandated focus of the batch.
  - The AD facade method table (`:53-186`) and all five interface sections (`:198-403`) are fragment-heavy API claims → Playbook A rule 7 hand-verification against `AD.java` / `MixedMode.java` / `IDiff*.java` at HEAD. Any row documenting a removed method dies with the purge.
  - `快速使用`/`相关文档` absent → ADD `## Quick Start` (complete runnable class using the `AD` facade), `## See Also`, TOC; ADD `## Examples` section linking `examples/Autodiff-Examples.md` (in-tree form, direct — Examples migrates later in this batch, but the link form depends on when you write it: from `docs/en/Autodiff-Reference.md` the in-tree form is `examples/Autodiff-Examples.md` which resolves only AFTER Task 2 — so Task 1 must write the TWO-PHASE form `../examples/Autodiff-Examples.md` (valid while legacy exists), flipped to `examples/Autodiff-Examples.md` in Task 2's commit).
  - Numeric claims (`28 种算子`, op counts, performance characteristics `:408`) → recompute or reword.
  - Positioning sentence names the `AD` facade.
- [ ] **Step 2:** Playbook B steps 3–8 (template → parity → purity → markers → links --fix + verify → mvn). Link count must reach **48**.
- [ ] **Step 3:** Playbook B step 8b — re-grep the 3 names. Flip every target listed above (they die THIS commit). Root READMEs flip only `:756` each (keep `:774` Examples transitional). Tree README `:38`/`:34`: flip the Reference link only. Do NOT touch op_schema links (`:76`/`:72`) — target still legacy.
- [ ] **Step 4:** Playbook B step 9 — atomicity check (`git diff --cached --name-only` must show: `D docs/Autodiff-Reference.md`, the 2 new tree files, the listed flips — and NOTHING else), then commit `docs(batch5): migrate Autodiff-Reference to en/zh trees`.

---

### Task 2: Autodiff-Examples (examples, 891 lines — 26 java fences, includes the HPC purge fence)

**Files:**
- Delete: `docs/examples/Autodiff-Examples.md`
- Create: `docs/en/examples/Autodiff-Examples.md`, `docs/zh/examples/Autodiff-Examples.md`
- Link flips: `README.md:774`, `README.zh-CN.md:774`, `docs/en/README.md:38` (Examples half), `docs/zh/README.md:34` (Examples half), plus Task 1's forward link from `docs/en|zh/Autodiff-Reference.md` (`../examples/Autodiff-Examples.md` → `examples/Autodiff-Examples.md`, two-phase)

- [ ] **Step 1:** Playbook B steps 1–2. Watch:
  - **HPC purge:** `:794-796` inside `图工具示例` fence → rewrite to `AD.tryGpuExecute` (verified `AD.java:858/:870`) or remove; fence must still compile and its annotated output must match a real run.
  - 26 complete-class java fences → compile AND run in scratch outside the repo; annotated outputs must match actual runs (batch-4 lesson: outputs must be backend-portable — if a result depends on solver/seed choice, verify stability across 3 runs or reword).
  - 21 mixed h2 sections — fragments in 前向模式/混合模式/自定义操作/VJP/vmap/融合/Neural ODE/高阶/矩阵/稀疏/复数/FP32/Tensor/图工具/检查点/在线学习 all hand-verified per Playbook A rule 7.
  - ADD TOC + Quick Start (smallest complete example) + See Also (link back to `../Autodiff-Reference.md` — topic doc already migrated this batch → in-tree form directly); example-doc rule: links back to topic guide.
  - Facade rule 9: prefer `AD.*` factories in newly authored text; verify conversions against `AD.java` signatures.
- [ ] **Step 2:** Playbook B steps 3–8; link count **50**.
- [ ] **Step 3:** step 8b flips (root `:774` ×2, tree `:38`/`:34` Examples halves, Autodiff-Reference's forward Examples link two-phase flip — Reference gets re-staged, expected).
- [ ] **Step 4:** step 9 atomicity check → commit `docs(batch5): migrate Autodiff-Examples to en/zh trees`.

---

### Task 3: op_schema (245 lines — AUTO-GENERATED, no split; TWO commits)

**Files:**
- Commit 3a (`chore`): `src/main/java/com/yishape/lab/math/codegen/DocGenerator.java`, `src/test/java/com/yishape/lab/math/codegen/DocGeneratorTest.java`, `.github/workflows/schema-check.yml`, + new `docs/en/op_schema.md` (generator output)
- Commit 3b (`docs`): Create `docs/zh/op_schema.md` (hand-translated), Delete `docs/op_schema.md`, flip `docs/en/README.md:76` → `op_schema.md`, `docs/zh/README.md:72` → `op_schema.md`

**Adjudicated deviation from design §4:** the design puts op_schema in batch 5 but never addresses that it is auto-generated (banner: `Do not edit by hand … CI rejects an out-of-sync doc`). Splitting it as a normal mixed doc is impossible (0 mixed content), and hand-editing the EN tree copy would be silently overwritten by the next `CodegenTool` run. Resolution: retarget the codegen chain to `docs/en/op_schema.md` (byte-identical content move), hand-translate a ZH snapshot, exempt both from the template checker, and register a ZH-sync discipline item at batch close.

- [ ] **Commit 3a — Step 1: retarget the codegen chain**
  - `DocGenerator.java`: `OP_SCHEMA_MD` → `PROJECT_ROOT.resolve("docs/en/op_schema.md")`; update the path mentions in Javadoc (`:16,:20,:38`) and printlns (`:44,:46`). NO change to generated CONTENT.
  - `DocGeneratorTest.java`: path `:23` → `docs/en/op_schema.md`; update Javadoc `:14`. Assertion message strings may keep the bare name.
  - `.github/workflows/schema-check.yml`: `'docs/op_schema.md'` → `'docs/en/op_schema.md'` in the checked-files list (leave `GraphOpSchema.java` entry alone).
  - Generate the EN file: run `mvn test -Dtest=DocGeneratorTest` (tests call `generate()`; fallback order applies) → creates `docs/en/op_schema.md`. Verify byte-identity: `cmp docs/op_schema.md docs/en/op_schema.md` (or `fc`) → identical. Re-run the test → 4/4 green; `git status` shows no further change (idempotent).
  - Links: `python scripts/check_doc_links.py` → scanned **51** (the new en file joined the scan), 0 unresolved.
  - Stage EXACTLY: the 2 java files + yml + `docs/en/op_schema.md`. Verify `git diff --cached --name-only` shows only those 4 paths (NEVER `src` wildcards — the tree holds ~330 WIP files; `src/main/java/.../codegen/` must be staged file-by-file). Commit: `chore(batch5): retarget op_schema codegen to docs/en tree` + `Co-Authored-By: Claude Code <noreply@anthropic.com>`.
- [ ] **Commit 3b — Step 2: ZH snapshot + legacy deletion + flips**
  - Create `docs/zh/op_schema.md`: hand-translate ALL human prose (H1, section intros, Summary labels, column explanations, Fusion Patterns + Backend Coverage prose, matrix `Description` column values) into native Chinese; data cells (op tags, arity, ✅/❌, fused-variant names, param names, all counts) stay BYTE-IDENTICAL to EN (item 24). First line under H1: a blockquote banner in Chinese stating this is a hand-translated snapshot of the auto-generated `docs/en/op_schema.md` and must be re-synced whenever `OpRegistry` changes and CodegenTool regenerates — path in BACKTICKS, **no markdown link** (keeps `--parity` at links=0).
  - `git rm docs/op_schema.md`; flip `docs/en/README.md:76` → `[op_schema.md](op_schema.md)`; `docs/zh/README.md:72` → same-dir form.
  - Gates: template `check_doc_template.py docs/en/op_schema.md docs/zh/op_schema.md` → **not run** (exempt); parity `--parity docs/en/op_schema.md docs/zh/op_schema.md` → `PARITY_OK fences=0 links=0`; `han_purity_scan.py docs/en/op_schema.md` → 0 (it is pure English by generation); `zh_fence_comment_scan.py docs/zh/op_schema.md` → 0; TODO grep empty; links → scanned **52**, 0 unresolved; Playbook C grep → empty; mvn 31 green; **`mvn test -Dtest=DocGeneratorTest` → 4/4** and working tree still clean after (regen idempotent); book/ + 3-name grep — `op_schema.md` hits in book/ must be empty (measured empty at plan time).
  - Atomicity: `git diff --cached --name-only` = `D docs/op_schema.md`, `A docs/zh/op_schema.md`, the 2 README flips. Commit `docs(batch5): migrate op_schema to en/zh trees` + attribution.

---

### Task 4: Batch-5 acceptance

**Files:** none new — verification only, plus any fixes it surfaces (commit only if changes appear).

- [ ] **Step 1: Structure & deletion gates**

```bash
ls docs/*.md | wc -l              # 11 - 2 = 9   (batch 5 deletes 2 TOP-LEVEL files)
ls docs/examples/*.md | wc -l     # 5 - 1 = 4
diff <(cd docs/en && find . -name '*.md' | sort) <(cd docs/zh && find . -name '*.md' | sort)   # empty
test ! -f docs/Autodiff-Reference.md && test ! -f docs/op_schema.md && test ! -f docs/examples/Autodiff-Examples.md && echo LEGACY_GONE
```

Expected: `9`, `4`, empty diff, `LEGACY_GONE`. (Measured per register item 25 — report actuals.)

- [ ] **Step 2: Template + markers + purity + stale**

```bash
find docs/en docs/zh -name '*.md' ! -name 'README.md' ! -name 'op_schema.md' | sort | xargs python scripts/check_doc_template.py
# expected: checked 46 markdown file(s): 0 problem(s), exit 0  — content files minus generated op_schema pair
grep -rn "TODO-i18n" docs/en docs/zh                            # empty
python scripts/han_purity_scan.py docs/en                       # only switcher + string-literal Han
python scripts/zh_fence_comment_scan.py docs/zh                 # exit 0
grep -rn 'HpcGraphExecutor\|tryHpcExecute\|HpcAutodiff\|Java 21\|column-major\|列主序\|MCLP/README.md\|MCQP/README.md\|DML/README.md' docs/en docs/zh   # empty
```

- [ ] **Step 3: Parity all 24 pairs**

```bash
for p in Vector-Operations Matrix-Operations Math-Utilities Complex-Operations Sparse-Operations DataFrame-Operations Statistics-Operations Machine-Learning DML-Operations Optimization-Algorithms MCLP-Operations MCQP-Operations Autodiff-Reference op_schema; do python scripts/split_bilingual_docs.py --parity docs/en/$p.md docs/zh/$p.md || echo "FAIL $p"; done
for p in Vector-Examples Matrix-Examples Math-Utilities-Examples DataFrame-Examples Statistics-Examples Machine-Learning-Examples DML-Examples Optimization-Examples MCLP-Examples Autodiff-Examples; do python scripts/split_bilingual_docs.py --parity docs/en/examples/$p.md docs/zh/examples/$p.md || echo "FAIL $p"; done
```

Expected: 24× `PARITY_OK`, no FAIL lines (14 topic + 10 examples).

- [ ] **Step 4: Links + index flips**

```bash
python scripts/check_doc_links.py --fix
python scripts/check_doc_links.py    # expect scanned 52 file(s): 0 fixed, 0 unresolved (2 roots + 25 en + 25 zh)
# legacy-form check — SCOPED (register item 17b: ../X.md FROM docs/{en,zh}/examples/ is VALID in-tree):
grep -rn '\.\./Autodiff-Reference\.md' README.md README.zh-CN.md docs/en/*.md docs/zh/*.md   # topic-level: expect empty
grep -rn '\.\./examples/Autodiff-Examples\.md' README.md README.zh-CN.md docs/en/*.md docs/zh/*.md   # expect empty
grep -rn 'docs/Autodiff-Reference\.md\|docs/op_schema\.md\|docs/examples/Autodiff-Examples\.md' README.md README.zh-CN.md book/   # empty — all flipped
```

Note: links to NOT-yet-migrated docs (e.g. `../Signal-Processing.md`) remaining — that is correct.

- [ ] **Step 5: Compile harness + codegen sync**

```bash
mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q   # Tests run: 31 (fallback order applies)
mvn test -Dtest=DocGeneratorTest -q                                                          # Tests run: 4, and docs/en/op_schema.md unchanged after (idempotent)
git status --porcelain -- docs/en/op_schema.md                                               # empty after the two test runs
```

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
git commit -m "docs(batch5): acceptance fixes for Autodiff docs

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

If steps 1–6 produced NO changes, commit nothing and say so.

---

## After batch 5

1. Two-stage reviews were per-task; capstone review for the WHOLE batch (fresh agent, seam checks: atomicity per commit — INCLUDING the 3a `chore` commit's exact 4-path scope, no WIP contamination, fix-survival, register dispositions, plan-deviation evaluation including the measured numbers and the op_schema adjudication, batch consistency, nothing dangling).
2. Update register (`memory/batch0-bilingual-docs-deferred-register.md`): mark batch-5 closed; dispose batch-5 items; **add new item: `docs/zh/op_schema.md` ZH-snapshot sync discipline** (every OpRegistry change / CodegenTool regen must be followed by a manual ZH re-sync); fold any src observations from this batch's reviews.
3. Then batch 6 per design §4 (Signal-Processing, Time-Series, Audio + 3 examples) — plan auto-written per standing authorization (2026-10-05: 「后续批次直接自动开写，别再问我」), no user confirmation.
