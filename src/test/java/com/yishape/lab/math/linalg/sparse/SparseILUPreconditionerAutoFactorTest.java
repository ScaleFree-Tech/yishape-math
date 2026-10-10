package com.yishape.lab.math.linalg.sparse;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.sparse.impl.SparseConjugateGradientSolver;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Item 11: {@code Linalg.sparseILU()} hands back an unfactored preconditioner.
 * CG solve must auto-factor it with the system matrix (or fail fast with a clear
 * {@link IllegalStateException}, never an AIOOBE deep in arraycopy).
 */
public class SparseILUPreconditionerAutoFactorTest {

    private static final double[][] A_DENSE = {
        {4, 1, 0},
        {1, 4, 1},
        {0, 1, 4}
    };
    private static final double[] B = {5, 6, 5};

    private static double residualNorm(ISparseMatrix A, IVector<Double> x, IVector<Double> b) {
        IVector<Double> Ax = A.multiply(x);
        double s = 0;
        for (int i = 0; i < b.length(); i++) {
            double d = b.get(i) - Ax.get(i);
            s += d * d;
        }
        return Math.sqrt(s);
    }

    /** Auto-factor path: sparseILU() + CG WITHOUT explicit factor(A) must solve accurately. */
    @Test
    public void unfactoredILU_autoFactorsAndSolves() {
        ISparseMatrix A = ISparseMatrix.fromDense(A_DENSE);
        IVector<Double> b = Linalg.vector(B);

        ISparsePreconditioner precond = Linalg.sparseILU();
        ISparseLinearSolver cg = Linalg.sparseSolverCG(1e-10, 100, precond);

        IVector<Double> x = cg.solve(A, b);

        assertNotNull(x);
        assertEquals(3, x.length());
        assertTrue(residualNorm(A, x, b) < 1e-8,
                "‖Ax−b‖ must be < 1e-8 after auto-factor, got " + residualNorm(A, x, b));
    }

    /** Explicit factor(A) path must keep working unchanged. */
    @Test
    public void explicitlyFactoredILU_stillSolves() {
        ISparseMatrix A = ISparseMatrix.fromDense(A_DENSE);
        IVector<Double> b = Linalg.vector(B);

        ISparsePreconditioner precond = Linalg.sparseILU();
        precond.factor(A);
        ISparseLinearSolver cg = Linalg.sparseSolverCG(1e-10, 100, precond);

        IVector<Double> x = cg.solve(A, b);

        assertTrue(residualNorm(A, x, b) < 1e-8,
                "‖Ax−b‖ must be < 1e-8 on explicit-factor path, got " + residualNorm(A, x, b));
    }

    /**
     * Floor guarantee: direct apply() on an unfactored preconditioner must throw
     * {@link IllegalStateException} with a usable message, not AIOOBE.
     */
    @Test
    public void apply_unfactored_throwsIllegalStateException() {
        ISparsePreconditioner precond = Linalg.sparseILU();
        IllegalStateException ex = assertThrows(IllegalStateException.class,
                () -> precond.apply(Linalg.vector(new double[]{1, 2, 3})));
        assertTrue(ex.getMessage().contains("not factored"),
                "ISE message must say the preconditioner is not factored, got: " + ex.getMessage());
    }

    /** Auto-factoring once leaves the preconditioner factored for subsequent solves. */
    @Test
    public void autoFactor_isSticky_forSubsequentSolves() {
        ISparseMatrix A = ISparseMatrix.fromDense(A_DENSE);
        IVector<Double> b = Linalg.vector(B);

        SparseILUPreconditioner precond = (SparseILUPreconditioner) Linalg.sparseILU();
        assertFalse(precond.isFactored(), "factory must return an unfactored instance");

        SparseConjugateGradientSolver cg = new SparseConjugateGradientSolver(1e-10, 100, precond);
        IVector<Double> x1 = cg.solve(A, b);
        assertTrue(precond.isFactored(), "solve() must have auto-factored the preconditioner");
        assertTrue(residualNorm(A, x1, b) < 1e-8);

        IVector<Double> x2 = cg.solve(A, b);
        assertTrue(residualNorm(A, x2, b) < 1e-8);
    }
}
