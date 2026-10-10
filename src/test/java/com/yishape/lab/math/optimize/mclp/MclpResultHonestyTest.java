package com.yishape.lab.math.optimize.mclp;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Result-honesty regression suite for the MCLP family (fix wave F5c).
 *
 * <p>Pins down four honesty defects:
 * <ul>
 *   <li><b>31</b> — RereAHP must not claim a numeric CR when no comparison matrix exists;
 *       a real matrix must report its true CR and warn (English, YishapeLogger) when CR ≥ 0.1.</li>
 *   <li><b>32</b> — RereLexicographic ideal/nadir must be computed under the ORIGINAL
 *       constraints (not the per-objective pin stack), and pins must be inequalities.</li>
 *   <li><b>33</b> — {@code getHypervolume()} must be unambiguous: computed value when
 *       computable, {@code NaN} when not. Never a fake {@code 0.0}.</li>
 *   <li><b>34</b> — RereTopsis intermediate weight rows must be pairwise distinct
 *       probability vectors, none equal to the all-uniform {@code 1/n} vector.</li>
 * </ul>
 */
@DisplayName("MCLP Result Honesty (F5c)")
public class MclpResultHonestyTest {

    private static final double TOL = 1e-6;

    // ==================== Problem fixtures ====================

    /** minimize x1, x2 s.t. x1+x2 >= 2, 0 <= x <= 6. True ideal [0,0], true nadir [6,6]. */
    private IVector[] c2() {
        return new IVector[]{
            Linalg.vector(new double[]{1, 0}),
            Linalg.vector(new double[]{0, 1})
        };
    }

    private IVector[] c3() {
        return new IVector[]{
            Linalg.vector(new double[]{1, 0}),
            Linalg.vector(new double[]{0, 1}),
            Linalg.vector(new double[]{1, 1})
        };
    }

    private IMatrix aub() {
        return Linalg.matrix(new double[][]{{-1, -1}, {1, 0}, {0, 1}});
    }

    private IVector bub() {
        return Linalg.vector(new double[]{-2, 6, 6});
    }

    /**
     * Triangle (0,0), (1,0), (0,1) with 3 objectives whose unique optima are the 3 distinct
     * vertices — used to prove Topsis candidate diversity.
     */
    private IVector[] c3Triangle() {
        return new IVector[]{
            Linalg.vector(new double[]{1, 1}),   // unique min at (0,0)
            Linalg.vector(new double[]{-1, 1}),  // unique min at (1,0)
            Linalg.vector(new double[]{1, -1})   // unique min at (0,1)
        };
    }

    private IMatrix aubTriangle() {
        return Linalg.matrix(new double[][]{{-1, 0}, {0, -1}, {1, 1}});
    }

    private IVector bubTriangle() {
        return Linalg.vector(new double[]{0, 0, 1});
    }

    // ==================== 31 — RereAHP CR honesty ====================

    @Test
    @DisplayName("31 — equal-weight fallback reason claims CR=N/A, never a numeric CR")
    void ahpFallbackReasonDoesNotFakeCr() {
        RereAHP solver = new RereAHP(); // no comparison matrix
        MclpResult result = solver.solve(c2(), aub(), bub(), null, null, null);

        String reason = result.getConvergenceReason();
        assertNotNull(reason);
        assertTrue(reason.contains("N/A"),
                "fallback reason must state CR=N/A, got: " + reason);
        assertFalse(reason.contains("CR=0"),
                "fallback reason must not claim a numeric CR (CR=0...), got: " + reason);
        // and certainly no formatted 4-decimal CR
        assertFalse(reason.matches(".*CR=\\d+\\.\\d+.*"),
                "fallback reason must not embed a numeric CR, got: " + reason);
    }

    @Test
    @DisplayName("31 — real comparison matrix reports its true CR in the reason")
    void ahpRealMatrixReasonCarriesTrueCr() {
        // Consistent matrix (CR ≈ 0)
        IMatrix consistent = RereAHP.createConsistentMatrix(new double[]{0.6, 0.3, 0.1});
        RereAHP solver = new RereAHP(consistent);
        MclpResult result = solver.solve(c3(), aub(), bub(), null, null, null);

        double cr = solver.getConsistencyRatio();
        String reason = result.getConvergenceReason();
        assertTrue(reason.contains("CR="), "real-matrix reason must carry CR, got: " + reason);
        assertFalse(reason.contains("N/A"), "real-matrix reason must not say N/A, got: " + reason);
        String formatted = String.format("%.4f", cr);
        assertTrue(reason.contains(formatted),
                "reason must carry the true CR " + formatted + ", got: " + reason);
    }

    @Test
    @DisplayName("31 — inconsistent matrix (CR >= 0.1) logs an English warn including the CR")
    void ahpInconsistentMatrixLogsWarn() {
        // Deliberately intransitive: A>B, B>C, but C>A  →  CR well above 0.1
        IMatrix inconsistent = Linalg.matrix(new double[][]{
            {1.0, 3.0, 0.5},
            {1.0 / 3.0, 1.0, 3.0},
            {2.0, 1.0 / 3.0, 1.0}
        });
        RereAHP solver = new RereAHP(inconsistent);
        double cr = solver.getConsistencyRatio();
        assertTrue(cr >= 0.1, "fixture must be inconsistent, got CR=" + cr);

        PrintStream originalErr = System.err;
        ByteArrayOutputStream captured = new ByteArrayOutputStream();
        String reason;
        try {
            System.setErr(new PrintStream(captured, true, StandardCharsets.UTF_8));
            MclpResult result = solver.solve(c3(), aub(), bub(), null, null, null);
            reason = result.getConvergenceReason();
        } finally {
            System.setErr(originalErr);
        }

        String errText = captured.toString(StandardCharsets.UTF_8);
        assertTrue(errText.toLowerCase().contains("warn"),
                "must log at WARN level, captured: " + errText);
        assertTrue(errText.contains("consistency ratio"),
                "warn must be English and name the consistency ratio, captured: " + errText);
        assertTrue(errText.contains(String.valueOf(cr)),
                "warn must include the CR value " + cr + ", captured: " + errText);
        // reason still carries the true CR
        assertTrue(reason.contains(String.format("%.4f", cr)),
                "reason must carry true CR, got: " + reason);
    }

    @Test
    @DisplayName("31 — setWeights after a matrix must not claim a numeric CR")
    void ahpSetWeightsAfterMatrixDoesNotFakeCr() {
        IMatrix inconsistent = Linalg.matrix(new double[][]{
                {1.0, 3.0, 0.5},
                {1.0 / 3.0, 1.0, 3.0},
                {2.0, 1.0 / 3.0, 1.0}
        });
        RereAHP solver = new RereAHP(inconsistent);
        assertTrue(solver.getConsistencyRatio() >= 0.1, "fixture must be inconsistent");

        solver.setWeights(new double[]{0.8, 0.1, 0.1});
        assertTrue(Double.isNaN(solver.getConsistencyRatio()),
                "manually-set weights have no computed CR; must be NaN, got " + solver.getConsistencyRatio());
        assertFalse(solver.isConsistent(), "must not claim consistent without a computation");

        MclpResult result = solver.solve(c3(), aub(), bub(), null, null, null);
        String reason = result.getConvergenceReason();
        assertFalse(reason.matches(".*CR=\\d+\\.\\d+.*"),
                "setWeights path must not embed a numeric CR, got: " + reason);
    }

    // ==================== 32 — RereLexicographic ideal/nadir ====================

    @Test
    @DisplayName("32 — 3-objective ideal/nadir finite, ideal <= every solution, ideal <= nadir")
    void lexicographicIdealNadirFiniteThreeObjectives() {
        RereLexicographic solver = new RereLexicographic(new int[]{0, 1, 2});
        solver.setTolerance(1e-6);
        MclpResult result = solver.solve(c3(), aub(), bub(), null, null, null);

        double[] ideal = result.getIdealPoint();
        double[] nadir = result.getNadirPoint();
        assertNotNull(ideal);
        assertNotNull(nadir);
        assertEquals(3, ideal.length);
        assertEquals(3, nadir.length);

        // Fail-before: these were [NaN, NaN, NaN]
        for (int i = 0; i < 3; i++) {
            assertTrue(Double.isFinite(ideal[i]), "ideal[" + i + "] must be finite, got " + ideal[i]);
            assertTrue(Double.isFinite(nadir[i]), "nadir[" + i + "] must be finite, got " + nadir[i]);
        }

        // True ideal under ORIGINAL constraints: min x1=0, min x2=0, min (x1+x2)=2
        assertEquals(0.0, ideal[0], 1e-4);
        assertEquals(0.0, ideal[1], 1e-4);
        assertEquals(2.0, ideal[2], 1e-4);

        // ideal <= nadir component-wise, and they must differ (not a collapsed pin point)
        boolean differs = false;
        for (int i = 0; i < 3; i++) {
            assertTrue(ideal[i] <= nadir[i] + TOL,
                    "ideal[" + i + "]=" + ideal[i] + " must be <= nadir[" + i + "]=" + nadir[i]);
            if (Math.abs(ideal[i] - nadir[i]) > 1e-4) {
                differs = true;
            }
        }
        assertTrue(differs, "ideal must not equal nadir (was a pinned-point artifact)");

        // ideal is a true lower bound: each component <= every solution's objective
        List<double[]> objs = result.getObjectiveValues();
        assertFalse(objs.isEmpty());
        for (double[] ov : objs) {
            for (int i = 0; i < 3; i++) {
                assertTrue(ideal[i] <= ov[i] + 1e-4,
                        "ideal[" + i + "]=" + ideal[i] + " must be <= solution obj " + ov[i]);
            }
        }
    }

    @Test
    @DisplayName("32 — 2-objective ideal is strictly better than the old pinned values")
    void lexicographicIdealBetterThanPinnedTwoObjectives() {
        RereLexicographic solver = new RereLexicographic(new int[]{0, 1});
        solver.setTolerance(1e-6);
        MclpResult result = solver.solve(c2(), aub(), bub(), null, null, null);

        double[] ideal = result.getIdealPoint();
        assertNotNull(ideal);
        assertEquals(2, ideal.length);
        for (int i = 0; i < 2; i++) {
            assertTrue(Double.isFinite(ideal[i]), "ideal[" + i + "] must be finite, got " + ideal[i]);
        }

        // Fail-before: ideal was pinned to [1e-6, 2.000001]; true ideal is [0, 0]
        double[] oldPinned = new double[]{1e-6, 2.000001};
        boolean strictlyBetter = false;
        for (int i = 0; i < 2; i++) {
            assertTrue(ideal[i] <= oldPinned[i] + TOL,
                    "ideal[" + i + "]=" + ideal[i] + " must be <= old pinned " + oldPinned[i]);
            if (ideal[i] < oldPinned[i] - 1e-4) {
                strictlyBetter = true;
            }
        }
        assertTrue(strictlyBetter,
                "ideal must be strictly better than the old pinned values " + java.util.Arrays.toString(oldPinned)
                        + ", got " + java.util.Arrays.toString(ideal));

        // ideal != nadir
        double[] nadir = result.getNadirPoint();
        assertNotNull(nadir);
        boolean differs = false;
        for (int i = 0; i < 2; i++) {
            assertTrue(ideal[i] <= nadir[i] + TOL);
            if (Math.abs(ideal[i] - nadir[i]) > 1e-4) {
                differs = true;
            }
        }
        assertTrue(differs, "ideal must not equal nadir");
    }

    // ==================== 33 — hypervolume honesty ====================

    @Test
    @DisplayName("33 — hypervolume is computed for non-Pareto solvers (no fake 0.0)")
    void hypervolumeComputedAcrossSolvers() {
        MclpResult ws = new RereWeightedSum(new double[]{0.5, 0.5}).solve(c2(), aub(), bub(), null, null, null);
        MclpResult ahp = new RereAHP().solve(c2(), aub(), bub(), null, null, null);
        MclpResult topsis = new RereTopsis(new double[]{0.5, 0.5}).solve(c2(), aub(), bub(), null, null, null);
        MclpResult pareto = new RereParetoOptimal(10).solve(c2(), aub(), bub(), null, null, null);

        // Contract: computable (bi-objective + nadir) → a real value, not the old default 0.0
        // standing in for "never computed". All of these have a nadir reference and solutions.
        for (MclpResult r : List.of(ws, ahp, topsis, pareto)) {
            double hv = r.getHypervolume();
            assertTrue(Double.isFinite(hv),
                    r.getSolverName() + " hypervolume must be finite (computed), got " + hv);
            assertTrue(hv >= 0.0, r.getSolverName() + " hypervolume must be >= 0, got " + hv);
        }
        assertTrue(pareto.getHypervolume() > 0.0,
                "Pareto hypervolume must be positive with solutions, got " + pareto.getHypervolume());
    }

    @Test
    @DisplayName("33 — hypervolume is NaN when not computable (3 objectives)")
    void hypervolumeNanWhenNotComputable() {
        MclpResult result = new RereLexicographic(new int[]{0, 1, 2}).solve(c3(), aub(), bub(), null, null, null);
        assertEquals(3, result.getNumObjectives());
        assertTrue(Double.isNaN(result.getHypervolume()),
                "bi-objective-only hypervolume must be NaN for 3 objectives, got " + result.getHypervolume());
    }

    @Test
    @DisplayName("33 — hypervolume is NaN when no reference point is available")
    void hypervolumeNanWithoutReference() {
        // Hand-built result: 2 objectives, solutions present, but no nadirPoint → not computable
        MclpResult result = new MclpResult.Builder()
            .addSolution(Linalg.vector(new double[]{1, 1}), new double[]{1.0, 1.0})
            .numObjectives(2)
            .numVariables(2)
            .build();
        assertTrue(Double.isNaN(result.getHypervolume()),
                "without a reference point hypervolume must be NaN, got " + result.getHypervolume());
    }

    @Test
    @DisplayName("33 — computed zero is distinguishable from uncomputed NaN")
    void hypervolumeZeroDistinguishableFromNan() {
        // A single solution AT the nadir reference dominates nothing → computed HV == 0.0
        MclpResult result = new MclpResult.Builder()
            .addSolution(Linalg.vector(new double[]{6, 6}), new double[]{6.0, 6.0})
            .numObjectives(2)
            .numVariables(2)
            .nadirPoint(new double[]{6.0, 6.0})
            .build();
        assertEquals(0.0, result.getHypervolume(), TOL,
                "computed zero volume must stay 0.0 (not NaN)");
    }

    @Test
    @DisplayName("33 — getHypervolume Javadoc states the NaN-uncomputable contract")
    void hypervolumeJavadocStatesContract() throws Exception {
        Path src = Path.of("src/main/java/com/yishape/lab/math/optimize/mclp/MclpResult.java");
        assertTrue(Files.exists(src), "source file must be reachable from the working directory: " + src.toAbsolutePath());
        String text = Files.readString(src, StandardCharsets.UTF_8);
        int idx = text.indexOf("public double getHypervolume()");
        assertTrue(idx > 0, "getHypervolume() must exist");
        // Look at the Javadoc block immediately preceding the getter
        int docStart = text.lastIndexOf("/**", idx);
        assertTrue(docStart > 0, "getHypervolume must have Javadoc");
        String doc = text.substring(docStart, idx);
        assertTrue(doc.contains("NaN"),
                "Javadoc must document the NaN-uncomputable contract, got:\n" + doc);
    }

    @Test
    @DisplayName("33 — MclpUtil.computeHypervolume: NaN for invalid input, true value otherwise")
    void mclpUtilHypervolumeContract() {
        assertTrue(Double.isNaN(MclpUtil.computeHypervolume(List.of(), new double[]{1, 1})),
                "empty front → NaN");
        assertTrue(Double.isNaN(MclpUtil.computeHypervolume(List.of(new double[]{0.0, 0.0}), null)),
                "null reference → NaN");
        assertTrue(Double.isNaN(MclpUtil.computeHypervolume(
                List.of(new double[]{0.0, 0.0, 0.0}), new double[]{1, 1, 1})),
                "3-obj reference → NaN (formula is bi-objective only)");

        // Single point (0,2) vs ref (6,6) → 6*4 = 24
        double hv = MclpUtil.computeHypervolume(List.of(new double[]{0.0, 2.0}), new double[]{6.0, 6.0});
        assertEquals(24.0, hv, TOL);

        // Mutually non-dominated pair {(0,2),(2,0)} vs ref (6,6):
        // union of [0,6]x[2,6] and [2,6]x[0,6] = 24+24-16 = 32 (NOT the inclusive sum 48)
        double hv2 = MclpUtil.computeHypervolume(
                List.of(new double[]{0.0, 2.0}, new double[]{2.0, 0.0}), new double[]{6.0, 6.0});
        assertEquals(32.0, hv2, TOL);
    }

    // ==================== 34 — RereTopsis intermediate weights ====================

    @Test
    @DisplayName("34 — intermediate weight rows are pairwise distinct probability vectors")
    void topsisIntermediateWeightsDistinct() {
        RereTopsis solver = new RereTopsis();
        int n = 3;
        int numToAdd = Math.max(3, n);
        List<double[]> rows = solver.generateIntermediateWeights(n, numToAdd);

        assertEquals(numToAdd, rows.size());
        double[] uniform = new double[]{1.0 / 3, 1.0 / 3, 1.0 / 3};

        int distinctCount = 0;
        for (int i = 0; i < rows.size(); i++) {
            double[] w = rows.get(i);
            assertEquals(n, w.length);
            double sum = 0.0;
            for (double v : w) {
                assertTrue(v >= -TOL, "weight must be >= 0, got " + v);
                sum += v;
            }
            assertEquals(1.0, sum, TOL, "row must be a probability vector");

            // Fail-before: every row collapsed to the all-uniform 1/n vector
            assertFalse(java.util.Arrays.equals(
                            new double[]{round3(w[0]), round3(w[1]), round3(w[2])},
                            new double[]{round3(uniform[0]), round3(uniform[1]), round3(uniform[2])}),
                    "row " + i + " must not be the all-uniform 1/n vector: " + java.util.Arrays.toString(w));
            // exact check too
            boolean isUniform = true;
            for (int j = 0; j < n; j++) {
                if (Math.abs(w[j] - 1.0 / n) > 1e-12) {
                    isUniform = false;
                    break;
                }
            }
            assertFalse(isUniform, "row " + i + " must not equal [1/3,1/3,1/3]");

            for (int k = 0; k < i; k++) {
                double[] other = rows.get(k);
                boolean same = true;
                for (int j = 0; j < n; j++) {
                    if (Math.abs(w[j] - other[j]) > 1e-12) {
                        same = false;
                        break;
                    }
                }
                assertFalse(same, "rows " + k + " and " + i + " must be distinct");
            }
            distinctCount++;
        }
        assertTrue(distinctCount >= 2, "need at least 2 distinct intermediate weight rows");
    }

    @Test
    @DisplayName("34 — 3-objective Topsis result carries >1 pairwise-distinct solutions")
    void topsisThreeObjectiveSolutionsDiverse() {
        RereTopsis solver = new RereTopsis(new double[]{1.0 / 3, 1.0 / 3, 1.0 / 3});
        MclpResult result = solver.solve(c3Triangle(), aubTriangle(), bubTriangle(), null, null, null);

        assertTrue(result.isConverged());
        List<IVector> sols = result.getSolutions();
        assertTrue(sols.size() > 1,
                "must return more than one candidate solution, got " + sols.size());

        for (int i = 0; i < sols.size(); i++) {
            for (int k = 0; k < i; k++) {
                assertFalse(sameSolution(sols.get(i), sols.get(k)),
                        "solutions " + k + " and " + i + " must be pairwise distinct");
            }
        }
        // selected index must point at a real entry
        int sel = result.getSelectedSolutionIndex();
        assertTrue(sel >= 0 && sel < sols.size(), "selectedSolutionIndex must be in range, got " + sel);
        assertNotNull(result.getSelectedSolution());
    }

    @Test
    @DisplayName("34 — old collapsed weight scheme is gone (no row equals uniform for n=4)")
    void topsisIntermediateWeightsNoUniformForN4() {
        RereTopsis solver = new RereTopsis();
        List<double[]> rows = solver.generateIntermediateWeights(4, 4);
        assertEquals(4, rows.size());
        for (double[] w : rows) {
            boolean isUniform = true;
            for (int j = 0; j < 4; j++) {
                if (Math.abs(w[j] - 0.25) > 1e-12) {
                    isUniform = false;
                    break;
                }
            }
            assertFalse(isUniform, "row must not be [0.25,0.25,0.25,0.25]: " + java.util.Arrays.toString(w));
        }
    }

    // ==================== helpers ====================

    private static double round3(double v) {
        return Math.round(v * 1000.0) / 1000.0;
    }

    private static boolean sameSolution(IVector a, IVector b) {
        if (a.length() != b.length()) {
            return false;
        }
        for (int i = 0; i < a.length(); i++) {
            if (Math.abs(((Number) a.get(i)).doubleValue() - ((Number) b.get(i)).doubleValue()) > 1e-8) {
                return false;
            }
        }
        return true;
    }
}
