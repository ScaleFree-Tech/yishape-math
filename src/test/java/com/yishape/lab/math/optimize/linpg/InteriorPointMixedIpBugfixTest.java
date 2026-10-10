package com.yishape.lab.math.optimize.linpg;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.OptResult;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Bug-fix proof for tracker #27: InteriorPointLinProgSolver ignored A_ub and
 * returned constraint-violating / degenerate points ([0,0,0]/Infinity through
 * Mixed-IP, x&rarr;1e30 walk on direct A_ub form).
 *
 * <p>Contract: either a correct finite solution matching the simplex
 * reference, or a documented refusal (IllegalStateException with a message).
 * Never a silently wrong answer.</p>
 */
public class InteriorPointMixedIpBugfixTest {

    private static final double TOL = 1e-3;

    /**
     * TestMixedIP model: min -4x1-3x2-2x3
     * s.t. 2x1+x2+x3 &lt;= 8, x1+2x2+x3 &lt;= 7, x1/x2 integer.
     * Simplex reference: [3,2,0] with value -18.
     */
    @Test
    public void mixedIpWithInteriorPointBase_matchesSimplex() {
        IVector c = Linalg.vector(new double[]{-4.0, -3.0, -2.0});
        IMatrix A_ub = Linalg.matrix(new double[][]{{2.0, 1.0, 1.0}, {1.0, 2.0, 1.0}});
        IVector b_ub = Linalg.vector(new double[]{8.0, 7.0});

        RereIntegerProg mip = new RereIntegerProg(new InteriorPointLinProgSolver());
        mip.addIntegerVariables(0, 1);

        OptResult result;
        try {
            result = mip.solve(c, A_ub, b_ub, null, null, null);
        } catch (IllegalStateException documentedRefusal) {
            assertNotNull(documentedRefusal.getMessage());
            assertFalse(documentedRefusal.getMessage().isBlank(),
                    "documented refusal must carry a message");
            return;
        }

        assertNotNull(result, "result must not be null");
        IVector x = result.getOptimalPoint();
        assertNotNull(x, "optimal point must not be null");

        // Never the known-wrong degenerate answer
        double x0 = num(x.get(0));
        double x1 = num(x.get(1));
        double x2 = num(x.get(2));
        boolean degenerateZero = Math.abs(x0) < TOL && Math.abs(x1) < TOL && Math.abs(x2) < TOL;
        boolean infiniteValue = Double.isInfinite(result.getOptimalValue())
                || Double.isNaN(result.getOptimalValue());
        assertFalse(degenerateZero && infiniteValue,
                "must never return [0,0,0]/Infinity, got " + x + " / " + result.getOptimalValue());

        // Correct answer matching simplex reference
        assertEquals(3.0, x0, TOL, "x1");
        assertEquals(2.0, x1, TOL, "x2");
        assertEquals(0.0, x2, TOL, "x3");
        assertEquals(-18.0, result.getOptimalValue(), TOL, "objective must match simplex -18");

        // Feasibility of the original inequalities
        assertTrue(2 * x0 + x1 + x2 <= 8.0 + TOL, "2x1+x2+x3 <= 8");
        assertTrue(x0 + 2 * x1 + x2 <= 7.0 + TOL, "x1+2x2+x3 <= 7");
    }

    /**
     * Direct A_ub form through the IP solver must either solve the LP
     * (max 4x+3y+2z = min -4x-3y-2z under the same inequalities, value -18)
     * or refuse with a documented exception. Never an unbounded walk.
     */
    @Test
    public void directAubLp_isSolvedOrDocumentedRefusal() {
        IVector c = Linalg.vector(new double[]{-4.0, -3.0, -2.0});
        IMatrix A_ub = Linalg.matrix(new double[][]{{2.0, 1.0, 1.0}, {1.0, 2.0, 1.0}});
        IVector b_ub = Linalg.vector(new double[]{8.0, 7.0});

        InteriorPointLinProgSolver solver = new InteriorPointLinProgSolver();
        OptResult result;
        try {
            result = solver.solve(c, A_ub, b_ub, null, null, null);
        } catch (IllegalStateException documentedRefusal) {
            assertNotNull(documentedRefusal.getMessage());
            assertFalse(documentedRefusal.getMessage().isBlank(),
                    "documented refusal must carry a message");
            return;
        }

        assertNotNull(result);
        IVector x = result.getOptimalPoint();
        assertNotNull(x);

        double x0 = num(x.get(0));
        double x1 = num(x.get(1));
        double x2 = num(x.get(2));
        double val = result.getOptimalValue();

        assertTrue(Double.isFinite(val), "objective must be finite, got " + val);
        assertTrue(Math.abs(x0) < 1e6 && Math.abs(x1) < 1e6 && Math.abs(x2) < 1e6,
                "iterate must not run away, got " + x);

        // Constraint satisfaction (A_ub actually consumed)
        assertTrue(2 * x0 + x1 + x2 <= 8.0 + 1e-2, "2x1+x2+x3 <= 8 violated by " + (2 * x0 + x1 + x2));
        assertTrue(x0 + 2 * x1 + x2 <= 7.0 + 1e-2, "x1+2x2+x3 <= 7 violated by " + (x0 + 2 * x1 + x2));
        assertTrue(x0 >= -1e-2 && x1 >= -1e-2 && x2 >= -1e-2, "x >= 0, got " + x);

        // Near the known LP optimum [3,2,0] / -18 (LP relaxation of the MIP)
        assertEquals(-18.0, val, 1e-2, "LP optimum is -18 at [3,2,0]");
    }

    private static double num(Object v) {
        return ((Number) v).doubleValue();
    }
}
