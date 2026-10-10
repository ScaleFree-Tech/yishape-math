package com.yishape.lab.math.optimize.mclp;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.util.Messages;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * F5b-C: {@code DecisionMakerResponse.newWeights} and {@code setWeights} never
 * validated length against the objective count, so a wrong-length weight vector
 * was written silently and later produced AIOOBE or mis-weighted rankings.
 *
 * <p>Contract: fail fast with an i18n {@link IllegalArgumentException} naming the
 * offending length and the expected objective count. The length-vs-dimension check
 * for {@code setWeights} lives at {@code solve()} entry, where both quantities are
 * known.</p>
 */
public class InteractiveWeightsLengthTest {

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

    @Test
    @DisplayName("F5b-C — in-loop newWeights length mismatch throws IAE")
    void inLoopNewWeightsLengthMismatch_throwsIae() {
        for (int badLen : new int[]{1, 3}) {
            RereInteractive solver = new RereInteractive(new RereInteractive.DecisionMakerCallback() {
                @Override
                public RereInteractive.DecisionMakerResponse provideFeedback(
                        IVector currentSolution, double[] objectiveValues, int iteration) {
                    return RereInteractive.DecisionMakerResponse.notSatisfiedAdjustWeights(
                            new double[badLen]);
                }

                @Override
                public double[] getAspirationLevels() {
                    // Non-matching target so the loop engages provideFeedback
                    return new double[]{5.0, 5.0};
                }
            });
            solver.setMaxIterations(3);

            IllegalArgumentException ex = assertThrows(IllegalArgumentException.class,
                    () -> solver.solve(simple2Obj(), simpleAub(), simpleBub(), null, null, null),
                    "newWeights length " + badLen + " must be rejected for 2 objectives");
            assertEquals(Messages.get("optimize.mclp.weights_length_mismatch",
                            "newWeights", badLen, 2),
                    ex.getMessage(),
                    "message must be the i18n length-mismatch text");
            assertTrue(ex.getMessage().contains(String.valueOf(badLen)),
                    "message must name the wrong length, was: " + ex.getMessage());
            assertTrue(ex.getMessage().contains("2"),
                    "message must name the expected length, was: " + ex.getMessage());
        }
    }

    @Test
    @DisplayName("F5b-C — correct-length newWeights still accepted (regression)")
    void correctLengthNewWeights_accepted() {
        final int[] feedbackCalls = {0};
        RereInteractive solver = new RereInteractive(new RereInteractive.DecisionMakerCallback() {
            @Override
            public RereInteractive.DecisionMakerResponse provideFeedback(
                    IVector currentSolution, double[] objectiveValues, int iteration) {
                feedbackCalls[0]++;
                if (feedbackCalls[0] >= 2) {
                    return RereInteractive.DecisionMakerResponse.satisfied();
                }
                return RereInteractive.DecisionMakerResponse.notSatisfiedAdjustWeights(
                        new double[]{0.7, 0.3});
            }

            @Override
            public double[] getAspirationLevels() {
                return new double[]{5.0, 5.0};
            }
        });
        solver.setMaxIterations(5);

        MclpResult result = solver.solve(simple2Obj(), simpleAub(), simpleBub(), null, null, null);
        assertNotNull(result);
        assertTrue(feedbackCalls[0] >= 1, "correct-length newWeights must be consumed");
    }

    @Test
    @DisplayName("F5b-C — setWeights rejects empty array")
    void setWeights_emptyArray_throwsIae() {
        RereInteractive solver = new RereInteractive();
        IllegalArgumentException ex = assertThrows(IllegalArgumentException.class,
                () -> solver.setWeights(new double[0]),
                "empty weights must be rejected");
        assertEquals(Messages.get("optimize.mclp.weights_empty", "weights"), ex.getMessage());
    }

    @Test
    @DisplayName("F5b-C — setWeights wrong length rejected at solve entry")
    void setWeights_wrongLength_throwsIaeAtSolve() {
        RereInteractive solver = new RereInteractive();
        solver.setWeights(new double[]{1.0, 2.0, 3.0}); // 3 weights, 2 objectives

        IllegalArgumentException ex = assertThrows(IllegalArgumentException.class,
                () -> solver.solve(simple2Obj(), simpleAub(), simpleBub(), null, null, null),
                "weights length 3 must be rejected for 2 objectives at solve entry");
        assertEquals(Messages.get("optimize.mclp.weights_length_mismatch", "weights", 3, 2),
                ex.getMessage(),
                "message must be the i18n length-mismatch text naming weights");
    }

    @Test
    @DisplayName("F5b-C — correct-length setWeights still works (regression)")
    void setWeights_correctLength_accepted() {
        RereInteractive solver = new RereInteractive();
        solver.setWeights(new double[]{0.8, 0.2});
        solver.setMaxIterations(3);

        MclpResult result = solver.solve(simple2Obj(), simpleAub(), simpleBub(), null, null, null);
        assertNotNull(result);
        assertTrue(result.getNumSolutions() >= 1);
    }
}
