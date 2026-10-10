# Item 64 — Doc Factory-Rewrite Batch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Adjudicate every `new Rere*` occurrence in the bilingual doc trees — keep intentional wrong-vs-right demos, rewrite genuine normal-usage violations to facade-factory style — then gate and land the batch.

**Architecture:** One implementer per EN/ZH doc pair (parallel, edit-only — controller does all git), adjudication rule fixed by user directive, factory mapping verified against source, per-pair gates + one full docs compile gate, conditional Task 11 closes factory API gaps before its hits can be rewritten.

**Tech Stack:** Java 25 (`javac` for fragment checks), JUnit launcher recipe (`/tmp/ytr`), house gate scripts in `scripts/`.

---

## Ground truth (measured 2026-10-07)

- `grep -rn 'new Rere' docs/en docs/zh --include='*.md' | wc -l` → **162** hits across **20** files (10 EN/ZH pairs). Note: item 64's original "146/14" predates 3 migrated files (API-DESIGN-PHILOSOPHY, YSD-Model-Serialization, API-Reference) — full-tree scope is 162/20.
- `git status --porcelain docs/` → **clean** (no WIP in docs; safe to edit and commit directly).
- Distinct instantiated classes (EN+ZH combined counts): `RereLogisticRegression` 24, `RereIntegerProg` 22, `RereLBFGS` 20, `RereXGboost` 16, `RereSimplexLinProgSolver` 12, `RereLinearRegression` 12, `RereRandomForest` 10, `RereInteractive` 10, `RereOnlineAdam` 8, `RereXXX` 6, `RereOnlineSGD` 6, `RereLineSearch` 6, `RereDoubleMatrix` 6, `RereSteepestDescent` 4, `RereDFP` 4, `RereConjugateGradient` 4, `RereDiagDml` 2.

### Adjudication rule (user directive, 2026-10-07)

1. **KEEP — deliberate comparison demo.** The hit appears as wrong-vs-right teaching: prefixed by `// ❌ Wrong:` / `// ❌ 错误：`, inside a `> **Caution**` block quoting legacy wrong code, or in prose that explicitly negates it ("never `new RereXXX()`", "do not `new ...`", "禁止 `new ...`"). Keep byte-identical. If a KEEP demo lacks its negation/Caution framing, the framing is missing, not the demo — flag it in the report instead of deleting the demo.
2. **REWRITE — presented as normal usage.** Bare instantiation in a usage example or snippet the reader is meant to copy (e.g. `RereLBFGS optimizer = new RereLBFGS();`). Convert to facade-factory style per the mapping table; the example must still compile and preserve its arithmetic/behavioral intent.
3. **GAP — no factory path exists.** Do NOT invent a factory and do NOT leave a REWRITE-class hit untouched silently: record it in the task report as `GAP: file:line — config call — missing factory/overload`, leave the code as-is, and let Task 11 add the src factory (with tests) before those hits get rewritten.

### Factory mapping (verified against source 2026-10-07)

| Doc instantiation | Factory | Source anchor | Notes |
|---|---|---|---|
| `new RereLogisticRegression(...)` | `ML.clf.logisticRegression()` / `(l1, l2)` | `ClfWrapper.java:35,55` | map ctor args to overload args |
| `new RereRandomForest(...)` | `ML.clf.randomForest()` | `ClfWrapper.java:77` | extra ctor args → GAP unless setter/overload exists |
| `new RereXGboost()` | `ML.clf.xGboost()` (capital G) | `ClfWrapper.java:100` | `ML.clf.xgboost()` does NOT compile — measured previously |
| `new RereLinearRegression(...)` | `ML.reg.linear(...)` | `RegWrapper.java:23,36,49` | factory is `linear`, NOT `linearRegression` |
| `new RereDiagDml(...)` | `ML.dml.diagDml([elasticTotalWeight])` | `DmlWrapper.java:301,312` | |
| `new RereLBFGS(...)` | `Opts.lbfgs()` / `lbfgs(tol, maxSteps)` / `lbfgs(type)` / `lbfgs(tol, maxSteps, type)` | `Opts.java:55-99` | `setMaxIterations(n)` ≈ `maxSteps` param |
| `new RereConjugateGradient()` | `Opts.conjugateGradient()` | `Opts.java:138` | no-param factory → setter lines = GAP check |
| `new RereDFP()` | `Opts.dfp()` | `Opts.java:146` | same as above |
| `new RereSteepestDescent()` | `Opts.steepestDescent()` | `Opts.java:154` | same as above |
| `new RereOnlineAdam(lr,b1,b2,eps,wd)` | `Opts.onlineAdam(lr,b1,b2)` | `Opts.java:169,183` | eps/wd ctor args → GAP if no setter path |
| `new RereOnlineSGD(lr,mom,wd)` | `Opts.onlineSGD()` | `Opts.java:222` | no-param factory → param args = GAP check |
| `new RereIntegerProg()` | `Opts.intLinProgSolver()` | `Opts.java:273` | |
| `new RereIntegerProg(baseSolver)` | GAP: `RereIntegerProg(ILinProgSolver)` exists (`linpg/RereIntegerProg.java:150`) but no `Opts` overload | | candidates for Task 11 |
| `new RereSimplexLinProgSolver()` | `Opts.simplexLinProgSolver()` | `Opts.java:289` | |
| `new RereInteractive()` / `new RereInteractive(cb)` | `Opts.mclp.interactiveMclp()` / `interactiveMclp(cb)` | `MclpWrapper.java:220,231` | callback type `RereInteractive.DecisionMakerCallback` stays (parameter type, not instantiation) |
| `new RereLineSearch(c1,c2,step)` | GAP: no factory, no setter on `IOptimizer` | | candidate for Task 11 |
| `new RereDoubleMatrix(...)` | KEEP — only in ❌ demos / negations (API-DESIGN-PHILOSOPHY) | | verify per hit |
| `new RereXXX()` | KEEP — negation placeholders (API-DESIGN/YSD/API-Reference) | | |

Setter caveat (why GAPs exist): `IOptimizer` exposes only `optimize(...)` (`IOptimizer.java:36-52`); `setMaxIterations` lives on concrete `Rere*` classes. A rewrite that changes the declared type to `IOptimizer` must not call concrete-only setters — use a parametrized factory overload, drop the optional line ONLY if the example remains correct and the "Optional" comment is adjusted honestly, or record a GAP.

### Amendment: cast ruling (controller-ratified, 2026-10-08, batch-wide)

**factory+cast is the setter-caveat option.** Keep the concrete declared type; replace only the RHS: `RereXxx x = (RereXxx) Facade.factory(...);`. The cast satisfies concrete-only setters without a GAP and without changing the example's shape. GAP remains ONLY when: (a) no factory exists at all (`RereLineSearch` — closed by Task 11's `Opts.lineSearch`), (b) ctor args have no overload AND no setter path, (c) the converted line fails `javac`. Precedents: `DmlWrapper.java:46-49`, `DML-Examples.md:111`, `MCLP-Operations.md:319`. Applies to all T-task rewrites from T1b onward.

### Validation gates (exact commands)

| Gate | Command | Pass criterion |
|---|---|---|
| Pair parity | `python scripts/split_bilingual_docs.py --parity docs/en/<X>.md docs/zh/<X>.md` | exit 0 (0 mismatch) |
| Template | `python scripts/check_doc_template.py docs/en/<X>.md docs/zh/<X>.md` | 0 findings (content files only — never tree READMEs) |
| ZH fence comments | `python scripts/zh_fence_comment_scan.py docs/zh/<X>.md` | report measured english-prose count; baseline for whole tree = 19 (13+6 DESIGN FPs); no NEW hits from this batch |
| Link scan | `python scripts/check_doc_links.py` | `scanned 74 file(s): 0 fixed, 0 unresolved` |
| `new Rere` recount | `grep -rn 'new Rere' docs/en docs/zh --include='*.md' \| grep -vE '❌\|never\|do not\|Caution\|禁止' ` | remaining hits = adjudicated KEEP set + recorded GAPs (report both lists; never quote raw counts without the adjudication breakdown) |
| Doc examples compile | `java -cp "$(cat /tmp/ytr/full_cp.txt)" RunTests com.yishape.lab.docs.DocExampleCompileTest` | `tests=1 ok=1 failed=0` (≈3 min; controller runs at batch end, NOT per task) |

Fragment compile-check recipe (for hits NOT inside a complete example — use for every REWRITE that the doc-compile gate will not cover):

```bash
# scratch OUTSIDE the repo; never write into the repo for checks
mkdir -p /tmp/frc && cat > /tmp/frc/Check.java <<'EOF'
// minimal class wrapping the rewritten lines (imports + main)
EOF
javac -encoding UTF-8 -cp "E:/work/yishape-math/target/classes" -d /tmp/frc /tmp/frc/Check.java && echo FRC_OK
```

Expected: `FRC_OK` with zero errors. If the call does not compile, the rewrite is wrong — fix it or record GAP; never leave a non-compiling rewrite.

### Commit strategy

- Implementers **never** run git mutations. Controller lands serially after each task's two-stage review: `git add -- <exact en/zh paths>` → verify `git diff --cached --no-renames --name-status` → commit `docs(item64): ...` ending `Co-Authored-By: Claude Code <noreply@anthropic.com>`. `pom.xml`, `src/**`, and all 333 WIP files are never staged (§7z / precise-pathspec rules).

---

### Task 1: MCLP-Operations pair (3 + 3 hits)

**Files:** `docs/en/MCLP-Operations.md`, `docs/zh/MCLP-Operations.md`

- [ ] Step 1: `grep -n 'new Rere' docs/en/MCLP-Operations.md docs/zh/MCLP-Operations.md` → expect 3 + 3.
- [ ] Step 2: Adjudicate each hit (rule 1/2/3). Likely center: `new RereInteractive(...)` blocks at `docs/en/MCLP-Operations.md:319,343` → `Opts.mclp.interactiveMclp(...)` if usage-class; the `DecisionMakerCallback` parameter type stays.
- [ ] Step 3: Rewrite REWRITE-class hits identically in both trees (code fences byte-identical EN==ZH — item 24). Adjust surrounding prose only when it named the concrete class (e.g. "RereInteractive solver" → "IMclpSolver solver"); keep ZH prose in Chinese.
- [ ] Step 4: Fragment compile-check every rewritten line (recipe above; `IMclpSolver`/`Opts` classes are already in `target/classes`).
- [ ] Step 5: Run pair gates (parity, template, zh scan on ZH file). Record measured numbers.
- [ ] Step 6: Report: per-hit adjudication table (line → KEEP/REWRITE/GAP + factory used), gate numbers, concerns. Status: DONE / DONE_WITH_CONCERNS / NEEDS_CONTEXT / BLOCKED. No git.

### Task 2: MCLP-Examples pair (2 + 2 hits)

**Files:** `docs/en/examples/MCLP-Examples.md`, `docs/zh/examples/MCLP-Examples.md`

- Same 6 steps as Task 1. Anchor: `docs/en/examples/MCLP-Examples.md:362` (`new RereInteractive(` + callback). Expected 2 + 2 hits.

### Task 3: Machine-Learning pair (14 + 14 hits)

**Files:** `docs/en/Machine-Learning.md`, `docs/zh/Machine-Learning.md`

- Same steps; expected 14 + 14. Classes: `RereLogisticRegression` / `RereRandomForest` / `RereXGboost` / `RereLinearRegression` (+ any `Rere` negation demos → KEEP). Map ctor args to overloads (`logisticRegression(l1,l2)`, `linear(lambda1,lambda2)`); extra ctor args without overload → GAP. Watch for prose mentioning `new RereXGboost()` as wrong usage → KEEP. Note the standing measured fact: `ML.clf.xGboost()` (capital G) is the only compiling name.

### Task 4: Machine-Learning-Examples pair (14 + 14 hits)

**Files:** `docs/en/examples/Machine-Learning-Examples.md`, `docs/zh/examples/Machine-Learning-Examples.md`

- Same steps; expected 14 + 14; same classes as Task 3. Example snippets here are heavier on constructors with hyperparameters — map or GAP, compile-check each rewrite.

### Task 5: Optimization-Algorithms pair (21 + 21 hits)

**Files:** `docs/en/Optimization-Algorithms.md`, `docs/zh/Optimization-Algorithms.md`

- Same steps; expected 21 + 21. Classes: `RereLBFGS` (416), `RereOnlineSGD` (518), `RereOnlineAdam` (619), `RereLineSearch` (690, 1419 — likely GAP), `RereSimplexLinProgSolver` (847), `RereIntegerProg` (1030, 1055, 1081, 1114, 1117, 1130), `RereConjugateGradient` (1221), `RereDFP` (1285), `RereSteepestDescent` (1343). Apply the setter caveat: `IOptimizer`-typed rewrites must not call concrete-only setters — parametrized overload / honest comment adjust / GAP.
- [ ] Report every setter-block decision explicitly (kept-with-factory-arg / dropped-with-comment / GAP).

### Task 6: Optimization-Examples pair (18 + 18 hits)

**Files:** `docs/en/examples/Optimization-Examples.md`, `docs/zh/examples/Optimization-Examples.md`

- Same steps; expected 18 + 18; same classes as Task 5 (anchors ~line 1685 `RereLineSearch`). Same setter-caveat reporting.

### Task 7: DML-Examples pair (1 + 1 hit)

**Files:** `docs/en/examples/DML-Examples.md`, `docs/zh/examples/DML-Examples.md`

- Same steps; expected 1 + 1. `new RereDiagDml(...)` → `ML.dml.diagDml(...)` (`DmlWrapper.java:301,312`).

### Task 8: API-DESIGN-PHILOSOPHY pair (5 + 5 hits) — adjudicate-only expectation

**Files:** `docs/en/API-DESIGN-PHILOSOPHY.md`, `docs/zh/API-DESIGN-PHILOSOPHY.md`

- [ ] Step 1: inventory (expect 5 + 5).
- [ ] Step 2: adjudicate — sampled contexts are all KEEP class: negation ("nothing ever calls `new RereXXX()`", line 37), comment negation (line 48), ❌ demo + Caution (lines 165/168-169, 369/372-373). Confirm every hit is KEEP; any REWRITE-class hit gets the normal treatment.
- [ ] Step 3–5: gates (files unchanged → still run parity/template/zh scan to confirm untouched-clean).
- [ ] Step 6: report with per-hit KEEP justification (which marker/negation it sits in).

### Task 9: YSD-Model-Serialization pair (2 + 2 hits) — adjudicate-only expectation

**Files:** `docs/en/YSD-Model-Serialization.md`, `docs/zh/YSD-Model-Serialization.md`

- Same as Task 8. Sampled: line 113 negation ("never `new RereXGboost()`"), line 136 Caution quoting legacy wrong code — KEEP both, confirm per hit.

### Task 10: API-Reference pair (1 + 1 hit) — adjudicate-only expectation

**Files:** `docs/en/API-Reference.md`, `docs/zh/API-Reference.md`

- Same as Task 8. Sampled line 50: "Prefer the facades; do not `new RereXXX()`" — KEEP.

### Task 11: GAP closures (conditional — runs only if Tasks 1–10 report gaps)

**Files:** varies — `src/main/java/com/yishape/lab/math/optimize/Opts.java` (+ wrapper classes as needed), one new/extended test, then the doc files holding the GAP hits.

- [ ] Step 1: collect GAP rows from Task reports; dedupe (e.g. `RereLineSearch` appears in 2 files × 2 trees).
- [ ] Step 2: per unique gap, minimal factory addition on the existing facade, delegating to the existing public ctor (facade code may `new Rere*` — §1 binds external callers, not the facade itself):
  - e.g. `RereLineSearch(c1,c2,step)` → `public static RereLineSearch lineSearch(double c1, double c2, double initialStepSize)` (return the concrete type only if interface-less use demands it; prefer an existing interface if one fits).
  - e.g. `RereIntegerProg(ILinProgSolver)` → `public static IIntegerProg intLinProgSolver(ILinProgSolver baseSolver)`.
  - e.g. param-less factories whose docs examples need ctor args (`conjugateGradient(maxIterations)`, `onlineSGD(lr,mom,wd)`, …) — each verified against the concrete ctor signature first.
- [ ] Step 3: TDD — write the failing test first (`src/test/java/com/yishape/lab/math/optimize/OptsFactoryGapTest.java`, JUnit 5) asserting each new factory returns the right type and preserves the passed parameters (getter assertions where available, behavioral assertion otherwise). Compile + run via launcher recipe (Phase 2 production-only fix; test added alongside).
- [ ] Step 4: rerun the affected doc tasks' rewrites + fragment checks.
- [ ] Step 5: precise commit for src+test: `git add -- <exact paths>`; status ` M` on `Opts.java`? → apply the WIP-hunk protocol from plan `2026-10-07-src-bug-fix-session.md` §WIP-PROTOCOL before committing.
- [ ] Step 6: targeted regression: `RunTests com.yishape.lab.math.optimize.OptsFactoryGapTest` + the nearest existing Opts/optimizer test classes (`find src/test -path '*optimize*' -name '*Test.java'`), all green.

### Task 12: Batch gates + landing (controller)

- [ ] Full `new Rere` recount + adjudication breakdown (KEEP list vs GAP list vs rewritten count = 162 total).
- [ ] All pair gates green across every touched file; `check_doc_links.py` → `scanned 74 file(s): 0 fixed, 0 unresolved`.
- [ ] `check_doc_template.py` on all content files (`find docs/en docs/zh -name '*.md' ! -name 'README.md' ! -name 'op_schema.md'` → 68) → 0.
- [ ] `RunTests com.yishape.lab.docs.DocExampleCompileTest` → `tests=1 ok=1 failed=0`.
- [ ] `zh_fence_comment_scan.py docs/zh` → english-prose measured count ≤ baseline 19, every new hit adjudicated.
- [ ] Serial precise-pathspec commits per task; then two-stage reviews (spec: adjudication correctness + factory truth + no fabricated claims; quality: bilingual style, gates, comment rules), fix rounds until ✅; capstone final review can BLOCK.

## Self-review notes

- Coverage: user directive (keep demos / rewrite violations / 开工) → Tasks 1–10 adjudication + rewrite, Task 11 gap mechanism, Task 12 gates. Mapping table verified against source this session (all anchors re-grepped). No TBDs; conditional Task 11 is a decision rule, not a placeholder.
- Type consistency: factories named exactly as in mapping table (`xGboost`, `linear`, `interactiveMclp`, `diagDml`) — implementers must re-verify anchors before use (source may move).
