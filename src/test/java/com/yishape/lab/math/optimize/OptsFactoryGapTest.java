package com.yishape.lab.math.optimize;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.linpg.IIntegerProg;
import com.yishape.lab.math.optimize.linpg.ILinProgSolver;
import com.yishape.lab.math.optimize.linpg.InteriorPointLinProgSolver;
import com.yishape.lab.math.optimize.linpg.highs.HighsIntegerProg;
import com.yishape.lab.math.optimize.linpg.RereIntegerProg;
import com.yishape.lab.math.optimize.linpg.simplex.RereSimplexLinProgSolver;
import com.yishape.lab.math.optimize.newton.RereOnlineAdam;
import com.yishape.lab.math.optimize.newton.RereOnlineSGD;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Behavior tests for the Opts factories that close the recorded item-64 factory GAPs
 * (lineSearch, integerProg(ILinProgSolver), onlineSGD 3-arg, onlineAdam 5-arg).
 */
public class OptsFactoryGapTest {

    // ---------- lineSearch ----------

    @Test
    public void lineSearch_configuresC1C2AndInitialStep() {
        RereLineSearch ls = Opts.lineSearch(1e-3, 0.8, 2.5);
        assertNotNull(ls);
        assertEquals(1e-3, ls.getC1(), 0.0);
        assertEquals(0.8, ls.getC2(), 0.0);
        assertEquals(2.5, ls.getInitialStepSize(), 0.0);
    }

    @Test
    public void lineSearch_docSiteValues_produceUsableSearcher() {
        RereLineSearch ls = Opts.lineSearch(1e-4, 0.9, 1.0);
        IObjectiveFunction objFun = x -> {
            double x1 = x.get(0);
            double x2 = x.get(1);
            return x1 * x1 + x2 * x2;
        };
        IGradientFunction grdFun = x -> {
            double x1 = x.get(0);
            double x2 = x.get(1);
            return Linalg.vector(new double[]{2 * x1, 2 * x2});
        };
        IVector currentPoint = Linalg.vector(new double[]{2.0, 2.0});
        IVector searchDirection = Linalg.vector(new double[]{-1.0, -1.0});
        IVector currentGradient = grdFun.computeGradient(currentPoint);

        double step = ls.search(currentPoint, searchDirection, objFun, grdFun, currentGradient);

        assertTrue(step > 0.0, "line search must return a positive step");
        double f0 = objFun.computeObjective(currentPoint);
        IVector newPoint = currentPoint.add(searchDirection.multiplyByScalar(step));
        assertTrue(objFun.computeObjective(newPoint) < f0, "step must decrease the objective");
    }

    // ---------- integerProg(ILinProgSolver) ----------

    @Test
    public void integerProg_usesThePassedBaseSolver() {
        RecordingLinProgSolver recording = new RecordingLinProgSolver(new RereSimplexLinProgSolver());
        RereIntegerProg solver = Opts.integerProg(recording);

        IVector c = Linalg.vector(new double[]{1.0, 1.0});
        IMatrix A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
        IVector b_eq = Linalg.vector(new double[]{3.0});
        solver.addIntegerVariables(0, 1);

        OptResult result = solver.solveEq(c, A_eq, b_eq);

        assertNotNull(result);
        assertTrue(recording.callCount > 0,
                "the base solver passed to the factory must be invoked during the IP solve");
    }

    @Test
    public void integerProg_simplexBase_and_interiorPointBase_bothSolve() {
        IVector c = Linalg.vector(new double[]{1.0, 1.0});
        IMatrix A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
        IVector b_eq = Linalg.vector(new double[]{3.0});

        RereIntegerProg simplexBased = Opts.integerProg(Opts.simplexLinProgSolver());
        simplexBased.addIntegerVariables(0, 1);
        OptResult r1 = simplexBased.solveEq(c, A_eq, b_eq);

        RereIntegerProg interiorBased = Opts.integerProg(new InteriorPointLinProgSolver());
        interiorBased.addIntegerVariables(0, 1);
        OptResult r2 = interiorBased.solveEq(c, A_eq, b_eq);

        assertEquals(3.0, r1.getOptimalValue(), 1e-6);
        assertEquals(3.0, r2.getOptimalValue(), 1e-6);
    }

    @Test
    public void integerProg_returnsNonHighs_intLinProgSolver_stillReturnsHighs() {
        IIntegerProg high = Opts.intLinProgSolver();
        assertTrue(high instanceof HighsIntegerProg,
                "no-arg intLinProgSolver() must keep returning HighsIntegerProg");

        RereIntegerProg custom = Opts.integerProg(Opts.simplexLinProgSolver());
        assertFalse(custom instanceof HighsIntegerProg,
                "integerProg(base) must wrap the passed base solver, not Highs");
    }

    @Test
    public void integerProg_exposesConcreteSettersUsedByDocSites() {
        RereIntegerProg solver = Opts.integerProg(Opts.simplexLinProgSolver());
        // concrete-only setters on the doc-site call sites
        solver.setMaxDepth(20);
        solver.setGapTolerance(1e-6);
        solver.setTolerance(1e-9);
        solver.setVerbose(false);
        solver.addIntegerVariables(0, 1);
        // if the factory returned only IIntegerProg this call site would not compile
        assertInstanceOf(RereIntegerProg.class, solver);
    }

    // ---------- onlineSGD / onlineAdam ----------

    @Test
    public void onlineSGD_threeArg_configuresLrMomentumWeightDecay() {
        IOnlineOptimizer opt = Opts.onlineSGD(0.1, 0.9f, 0.0001f);
        assertNotNull(opt);
        RereOnlineSGD sgd = assertInstanceOf(RereOnlineSGD.class, opt);
        assertEquals(0.1, sgd.getCurrentLearningRate(), 0.0);
        assertEquals(0.9f, sgd.getMomentum(), 0.0f);
        assertEquals(0.0001f, sgd.getWeightDecay(), 0.0f);
    }

    @Test
    public void onlineAdam_fiveArg_configuresAllParams() {
        IOnlineOptimizer opt = Opts.onlineAdam(0.002, 0.9, 0.999, 1e-8, 0.01);
        assertNotNull(opt);
        RereOnlineAdam adam = assertInstanceOf(RereOnlineAdam.class, opt);
        assertEquals(0.002, adam.getCurrentLearningRate(), 0.0);
        assertEquals(0.9f, adam.getBeta1(), 0.0f);
        assertEquals(0.999f, adam.getBeta2(), 0.0f);
        assertEquals(1e-8f, adam.getEpsilon(), 0.0f);
        assertEquals(0.01f, adam.getWeightDecay(), 0.0f);
    }

    @Test
    public void onlineSGD_existingNoArg_stillAvailable() {
        assertNotNull(Opts.onlineSGD());
    }

    @Test
    public void onlineAdam_existingThreeArg_stillAvailable() {
        IOnlineOptimizer opt = Opts.onlineAdam(0.01, 0.9, 0.999);
        RereOnlineAdam adam = assertInstanceOf(RereOnlineAdam.class, opt);
        assertEquals(0.01, adam.getCurrentLearningRate(), 0.0);
    }

    /** Records how many times an LP solve is requested, then delegates. */
    private static final class RecordingLinProgSolver implements ILinProgSolver {
        private final ILinProgSolver delegate;
        int callCount;

        RecordingLinProgSolver(ILinProgSolver delegate) {
            this.delegate = delegate;
        }

        @Override
        public OptResult solve(IVector c, IMatrix A_ub, IVector b_ub, IMatrix A_eq, IVector b_eq, IVector initX) {
            callCount++;
            return delegate.solve(c, A_ub, b_ub, A_eq, b_eq, initX);
        }
    }
}
