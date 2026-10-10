package com.yishape.lab.math.optimize;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.mcqp.IMcqpSolver;
import com.yishape.lab.math.optimize.mcqp.McqpResult;
import com.yishape.lab.math.optimize.mcqp.RereInteractiveQp;
import com.yishape.lab.math.optimize.mclp.IMclpSolver;
import com.yishape.lab.math.optimize.mclp.MclpResult;
import com.yishape.lab.math.optimize.mclp.RereInteractive;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Bug-fix proof for tracker #37: {@code McqpWrapper.interactiveQp(int)} had no
 * callback overload, asymmetric with {@code MclpWrapper.interactiveMclp(callback)}.
 * The facade-built solver therefore had no way to install a callback short of
 * casting to the concrete type, and {@code solve()} threw
 * {@code IllegalStateException("需要设置DecisionMakerCallback才能使用交互式方法")}.
 *
 * <p>Contract: {@code McqpWrapper.interactiveQp(int, RereInteractiveQp.DecisionMakerCallback)}
 * installs the callback at construction time (mirroring
 * {@code MclpWrapper.interactiveMclp(callback)}); {@code solve()} does not throw
 * ISE and invokes {@code provideFeedback} at least once. The no-callback
 * overload keeps its fail-fast ISE.</p>
 */
public class InteractiveCallbackOverloadTest {

    /** Two identical convex quadratics: min 1/2 x'x, ideal = [0, 0]. */
    private static IMatrix[] identityQ() {
        IMatrix I = Linalg.matrix(new double[][]{{1, 0}, {0, 1}});
        return new IMatrix[]{I, I.copy()};
    }

    private static IVector[] zeroC() {
        return new IVector[]{Linalg.vector(new double[]{0, 0}), Linalg.vector(new double[]{0, 0})};
    }

    /** x1 + x2 <= 1 (b_ub > 0 keeps InteriorPointQpSolver off the negative-b flip path). */
    private static IMatrix simpleAub() {
        return Linalg.matrix(new double[][]{{1, 1}});
    }

    private static IVector simpleBub() {
        return Linalg.vector(new double[]{1});
    }

    private static IVector[] mclp2Obj() {
        return new IVector[]{Linalg.vector(new double[]{1, 0}), Linalg.vector(new double[]{0, 1})};
    }

    private static IMatrix mclpAub() {
        return Linalg.matrix(new double[][]{{-1, -1}, {1, 0}, {0, 1}});
    }

    private static IVector mclpBub() {
        return Linalg.vector(new double[]{-2, 10, 10});
    }

    @Test
    @DisplayName("Defect 37 — interactiveQp(maxIterations, callback) solve() does not throw ISE, provideFeedback >= 1")
    void interactiveQpWithCallback_solvesAndInvokesFeedback() {
        final int[] feedbackCalls = {0};

        IMcqpSolver solver = McqpWrapper.interactiveQp(4,
                new RereInteractiveQp.DecisionMakerCallback() {
                    @Override
                    public RereInteractiveQp.DecisionMakerResponse provideFeedback(
                            IVector currentSolution, double[] objectiveValues, int iteration) {
                        feedbackCalls[0]++;
                        return new RereInteractiveQp.DecisionMakerResponse(
                                null, feedbackCalls[0] >= 2, "ok");
                    }
                });

        assertNotNull(solver);

        McqpResult result = assertDoesNotThrow(
                () -> solver.solve(identityQ(), zeroC(), simpleAub(), simpleBub(), null, null, null),
                "interactiveQp(maxIterations, callback).solve() must not throw IllegalStateException");

        assertNotNull(result);
        assertTrue(feedbackCalls[0] >= 1,
                "counting callback's provideFeedback must be invoked at least once, was "
                        + feedbackCalls[0]);
        assertTrue(result.getNumSolutions() >= 1,
                "solve must produce at least one solution, got " + result.getNumSolutions());
    }

    @Test
    @DisplayName("Defect 37 — no-callback overload keeps fail-fast ISE")
    void interactiveQpWithoutCallback_stillThrowsIse() {
        IMcqpSolver solver = McqpWrapper.interactiveQp(4);

        IllegalStateException ex = assertThrows(IllegalStateException.class,
                () -> solver.solve(identityQ(), zeroC(), simpleAub(), simpleBub(), null, null, null),
                "interactiveQp(maxIterations) without a callback must keep failing fast");
        assertTrue(ex.getMessage().contains("DecisionMakerCallback"),
                "ISE message must name the missing callback, was: " + ex.getMessage());
    }

    @Test
    @DisplayName("Defect 37 — facade symmetry: MCLP and MCQP both accept callbacks with analogous behaviour")
    void facadeCallbackSymmetry_mclpAndMcqp() {
        final int[] mclpFeedback = {0};
        final int[] mcqpFeedback = {0};

        IMclpSolver mclp = MclpWrapper.interactiveMclp(new RereInteractive.DecisionMakerCallback() {
            @Override
            public RereInteractive.DecisionMakerResponse provideFeedback(
                    IVector currentSolution, double[] objectiveValues, int iteration) {
                mclpFeedback[0]++;
                return RereInteractive.DecisionMakerResponse.satisfied();
            }

            @Override
            public double[] getAspirationLevels() {
                return new double[]{5.0, 5.0};
            }
        });

        IMcqpSolver mcqp = McqpWrapper.interactiveQp(4,
                new RereInteractiveQp.DecisionMakerCallback() {
                    @Override
                    public RereInteractiveQp.DecisionMakerResponse provideFeedback(
                            IVector currentSolution, double[] objectiveValues, int iteration) {
                        mcqpFeedback[0]++;
                        return new RereInteractiveQp.DecisionMakerResponse(null, true, "ok");
                    }
                });

        assertNotNull(mclp);
        assertNotNull(mcqp);

        MclpResult mclpResult = assertDoesNotThrow(
                () -> mclp.solve(mclp2Obj(), mclpAub(), mclpBub(), null, null, null));
        McqpResult mcqpResult = assertDoesNotThrow(
                () -> mcqp.solve(identityQ(), zeroC(), simpleAub(), simpleBub(), null, null, null));

        assertNotNull(mclpResult);
        assertNotNull(mcqpResult);
        assertTrue(mclpFeedback[0] >= 1,
                "MCLP callback must be invoked at least once, was " + mclpFeedback[0]);
        assertTrue(mcqpFeedback[0] >= 1,
                "MCQP callback must be invoked at least once, was " + mcqpFeedback[0]);
    }
}
