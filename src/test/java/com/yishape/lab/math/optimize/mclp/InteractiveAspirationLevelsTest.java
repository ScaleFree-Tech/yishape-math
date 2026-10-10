package com.yishape.lab.math.optimize.mclp;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Bug-fix proof for tracker #30: {@code DecisionMakerCallback.getAspirationLevels()}
 * was a dead API — declared once in {@code RereInteractive} and never called by
 * {@code solve()}.
 *
 * <p>Contract: when a callback is present, {@code solve()} calls
 * {@code getAspirationLevels()} exactly once before the main interaction loop and
 * uses a non-null/non-empty return as the initial aspiration levels. Observable
 * effect: a return matching the first solution's objective values suppresses the
 * feedback loop (converged on iteration 0); a non-matching return engages it.
 * A null return keeps the existing default path (ideal-point aspiration).</p>
 */
public class InteractiveAspirationLevelsTest {

    /** Two linear objectives: min x1 and min x2. */
    private static IVector[] simple2Obj() {
        return new IVector[]{Linalg.vector(new double[]{1, 0}), Linalg.vector(new double[]{0, 1})};
    }

    /** x1+x2 >= 2, 0 <= x1 <= 10, 0 <= x2 <= 10. */
    private static IMatrix simpleAub() {
        return Linalg.matrix(new double[][]{{-1, -1}, {1, 0}, {0, 1}});
    }

    private static IVector simpleBub() {
        return Linalg.vector(new double[]{-2, 10, 10});
    }

    /** Deterministic first-solution objective values on this problem (control run). */
    private static double[] controlFirstObjVals() {
        RereInteractive control = new RereInteractive();
        control.setMaxIterations(1);
        MclpResult r = control.solve(simple2Obj(), simpleAub(), simpleBub(), null, null, null);
        assertNotNull(r);
        assertTrue(r.getNumSolutions() >= 1);
        return r.getSelectedObjectiveValues();
    }

    @Test
    @DisplayName("Defect 30 — getAspirationLevels invoked exactly once; matching target suppresses feedback")
    void aspirationLevelsMatchingTarget_suppressesFeedback() {
        double[] firstObjVals = controlFirstObjVals();
        assertNotNull(firstObjVals);

        final int[] getAspirationCalls = {0};
        final int[] feedbackCalls = {0};

        RereInteractive solver = new RereInteractive(new RereInteractive.DecisionMakerCallback() {
            @Override
            public RereInteractive.DecisionMakerResponse provideFeedback(
                    IVector currentSolution, double[] objectiveValues, int iteration) {
                feedbackCalls[0]++;
                return RereInteractive.DecisionMakerResponse.satisfied();
            }

            @Override
            public double[] getAspirationLevels() {
                getAspirationCalls[0]++;
                return firstObjVals.clone();
            }
        });
        solver.setMaxIterations(3);

        MclpResult result = solver.solve(simple2Obj(), simpleAub(), simpleBub(), null, null, null);

        assertNotNull(result);
        assertEquals(1, getAspirationCalls[0],
                "getAspirationLevels must be invoked exactly once before the main loop");
        assertEquals(0, feedbackCalls[0],
                "aspiration levels matching the first solution must converge on iteration 0 "
                        + "without consulting provideFeedback");
        assertTrue(result.isConverged(),
                "matching aspiration levels must report convergence, reason="
                        + result.getConvergenceReason());
    }

    @Test
    @DisplayName("Defect 30 — non-matching target engages the feedback loop")
    void aspirationLevelsNonMatchingTarget_engagesFeedback() {
        final int[] getAspirationCalls = {0};
        final int[] feedbackCalls = {0};
        final double[][] firstFeedbackObjs = new double[1][];

        RereInteractive solver = new RereInteractive(new RereInteractive.DecisionMakerCallback() {
            @Override
            public RereInteractive.DecisionMakerResponse provideFeedback(
                    IVector currentSolution, double[] objectiveValues, int iteration) {
                if (feedbackCalls[0] == 0) {
                    firstFeedbackObjs[0] = objectiveValues.clone();
                }
                feedbackCalls[0]++;
                return RereInteractive.DecisionMakerResponse.satisfied();
            }

            @Override
            public double[] getAspirationLevels() {
                getAspirationCalls[0]++;
                return new double[]{5.0, 5.0};
            }
        });
        solver.setMaxIterations(3);

        MclpResult result = solver.solve(simple2Obj(), simpleAub(), simpleBub(), null, null, null);

        assertNotNull(result);
        assertEquals(1, getAspirationCalls[0],
                "getAspirationLevels must be invoked exactly once before the main loop");
        assertTrue(feedbackCalls[0] >= 1,
                "non-matching aspiration levels must engage provideFeedback");
        assertNotNull(firstFeedbackObjs[0]);
        assertNotEquals(5.0, firstFeedbackObjs[0][0], 1e-12,
                "callback target {5,5} must be used as the convergence target, "
                        + "not as the reported objective value");
    }

    @Test
    @DisplayName("Defect 30 — null return keeps the existing ideal-point default path")
    void aspirationLevelsNullReturn_keepsDefaultPath() {
        final int[] getAspirationCalls = {0};
        final int[] feedbackCalls = {0};

        RereInteractive solver = new RereInteractive(new RereInteractive.DecisionMakerCallback() {
            @Override
            public RereInteractive.DecisionMakerResponse provideFeedback(
                    IVector currentSolution, double[] objectiveValues, int iteration) {
                feedbackCalls[0]++;
                return RereInteractive.DecisionMakerResponse.satisfied();
            }

            @Override
            public double[] getAspirationLevels() {
                getAspirationCalls[0]++;
                return null;
            }
        });
        solver.setMaxIterations(3);

        MclpResult result = solver.solve(simple2Obj(), simpleAub(), simpleBub(), null, null, null);

        assertNotNull(result);
        assertEquals(1, getAspirationCalls[0],
                "getAspirationLevels must still be invoked exactly once");
        // Default aspiration is the ideal point [0, 0]; first solution is [2, 0]
        // on this problem, so the feedback loop must engage as before the fix.
        assertTrue(feedbackCalls[0] >= 1,
                "null return must keep the default ideal-point path and its feedback behaviour");
    }

    @Test
    @DisplayName("Defect 30 — callback absent, old behaviour unchanged (regression)")
    void noCallback_oldBehaviourUnchanged() {
        RereInteractive solver = new RereInteractive();
        solver.setMaxIterations(3);

        MclpResult result = solver.solve(simple2Obj(), simpleAub(), simpleBub(), null, null, null);

        assertNotNull(result);
        assertTrue(result.getNumSolutions() >= 1, "Should have at least one solution");
        assertNotNull(result.getSelectedSolution(), "Should have a selected solution");
        double[] objs = result.getSelectedObjectiveValues();
        assertNotNull(objs);
        for (double v : objs) {
            assertTrue(Double.isFinite(v), "objective values must stay finite");
        }
    }

    @Test
    @DisplayName("Defect 30 — setAspirationLevels still honoured when callback returns null")
    void setAspirationLevels_honouredWhenCallbackReturnsNull() {
        final int[] getAspirationCalls = {0};
        final int[] feedbackCalls = {0};

        RereInteractive solver = new RereInteractive(new RereInteractive.DecisionMakerCallback() {
            @Override
            public RereInteractive.DecisionMakerResponse provideFeedback(
                    IVector currentSolution, double[] objectiveValues, int iteration) {
                feedbackCalls[0]++;
                return RereInteractive.DecisionMakerResponse.satisfied();
            }

            @Override
            public double[] getAspirationLevels() {
                getAspirationCalls[0]++;
                return null;
            }
        });
        solver.setMaxIterations(3);
        // Explicit field aspiration matching the first solution must win over ideal-point default
        solver.setAspirationLevels(controlFirstObjVals());

        MclpResult result = solver.solve(simple2Obj(), simpleAub(), simpleBub(), null, null, null);

        assertNotNull(result);
        assertEquals(1, getAspirationCalls[0]);
        assertEquals(0, feedbackCalls[0],
                "setAspirationLevels must remain the default-path source when the callback returns null");
        assertTrue(result.isConverged());
    }

    @Test
    @DisplayName("Defect 30 — callback aspiration length != numObjectives throws IAE")
    void callbackAspirationLengthMismatch_throwsIae() {
        // numObjectives == 2 on simple2Obj(); return length 1 and length 3.
        for (int badLen : new int[]{1, 3}) {
            final int[] getAspirationCalls = {0};
            final double[] bad = new double[badLen];
            java.util.Arrays.fill(bad, 1.0);

            RereInteractive solver = new RereInteractive(new RereInteractive.DecisionMakerCallback() {
                @Override
                public RereInteractive.DecisionMakerResponse provideFeedback(
                        IVector currentSolution, double[] objectiveValues, int iteration) {
                    return RereInteractive.DecisionMakerResponse.satisfied();
                }

                @Override
                public double[] getAspirationLevels() {
                    getAspirationCalls[0]++;
                    return bad;
                }
            });
            solver.setMaxIterations(3);

            IllegalArgumentException ex = assertThrows(IllegalArgumentException.class,
                    () -> solver.solve(simple2Obj(), simpleAub(), simpleBub(), null, null, null),
                    "callback aspiration length " + badLen + " must be rejected for 2 objectives");
            assertTrue(ex.getMessage().contains("must match objective count"),
                    "message must name the objective-count contract, was: " + ex.getMessage());
            assertTrue(ex.getMessage().contains(String.valueOf(badLen)),
                    "message must name the wrong length, was: " + ex.getMessage());
            assertTrue(ex.getMessage().contains("2"),
                    "message must name the expected length, was: " + ex.getMessage());
        }
    }

    @Test
    @DisplayName("Defect 30 — empty callback aspiration array keeps the default path")
    void callbackAspirationEmptyArray_keepsDefaultPath() {
        final int[] getAspirationCalls = {0};
        final int[] feedbackCalls = {0};

        RereInteractive solver = new RereInteractive(new RereInteractive.DecisionMakerCallback() {
            @Override
            public RereInteractive.DecisionMakerResponse provideFeedback(
                    IVector currentSolution, double[] objectiveValues, int iteration) {
                feedbackCalls[0]++;
                return RereInteractive.DecisionMakerResponse.satisfied();
            }

            @Override
            public double[] getAspirationLevels() {
                getAspirationCalls[0]++;
                return new double[0];
            }
        });
        solver.setMaxIterations(3);

        MclpResult result = solver.solve(simple2Obj(), simpleAub(), simpleBub(), null, null, null);

        assertNotNull(result);
        assertEquals(1, getAspirationCalls[0],
                "getAspirationLevels must still be invoked exactly once");
        // Empty array is documented as the default path, same as null:
        // ideal-point aspiration [0,0] vs first solution [2,0] engages feedback.
        assertTrue(feedbackCalls[0] >= 1,
                "empty array must keep the default ideal-point path and its feedback behaviour");
    }

    @Test
    @DisplayName("Defect 30 — setAspirationLevels rejects empty array")
    void setAspirationLevels_emptyArray_throwsIae() {
        RereInteractive solver = new RereInteractive();
        IllegalArgumentException ex = assertThrows(IllegalArgumentException.class,
                () -> solver.setAspirationLevels(new double[0]),
                "empty aspirationLevels must be rejected");
        assertTrue(ex.getMessage().contains("aspirationLevels"),
                "message must name the parameter, was: " + ex.getMessage());
    }

    @Test
    @DisplayName("Defect 30 — in-loop adjust with wrong-length newAspirationLevels throws IAE")
    void inLoopAdjustAspirationLengthMismatch_throwsIae() {
        RereInteractive solver = new RereInteractive(new RereInteractive.DecisionMakerCallback() {
            @Override
            public RereInteractive.DecisionMakerResponse provideFeedback(
                    IVector currentSolution, double[] objectiveValues, int iteration) {
                // length 1 vs numObjectives 2
                return RereInteractive.DecisionMakerResponse.notSatisfiedAdjustAspiration(
                        new double[]{1.0}, 0.5);
            }

            @Override
            public double[] getAspirationLevels() {
                // valid length, non-matching so the loop engages provideFeedback
                return new double[]{5.0, 5.0};
            }
        });
        solver.setMaxIterations(3);

        IllegalArgumentException ex = assertThrows(IllegalArgumentException.class,
                () -> solver.solve(simple2Obj(), simpleAub(), simpleBub(), null, null, null),
                "in-loop newAspirationLevels length mismatch must be rejected");
        assertTrue(ex.getMessage().contains("must match objective count"),
                "message must name the objective-count contract, was: " + ex.getMessage());
        assertTrue(ex.getMessage().contains("1") && ex.getMessage().contains("2"),
                "message must name wrong and expected lengths, was: " + ex.getMessage());
    }
}
