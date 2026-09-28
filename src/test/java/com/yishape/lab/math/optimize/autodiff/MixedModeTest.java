package com.yishape.lab.math.optimize.autodiff;

import com.yishape.lab.math.autodiff.MixedMode;
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffVector;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

import com.yishape.lab.math.linalg.IFloatMatrix;
import com.yishape.lab.math.linalg.IFloatVector;

public class MixedModeTest {

    private static final float TOL = 1e-5f;

    @Test
    void testHvpSimpleQuadratic() {
        // f(x) = sum(x_i^2) = x·x, H = 2I, H @ v = 2*v
        IDiffVector x = AD.vector(new double[] { 1.0, 2.0, 3.0 });
        IFloatVector v = IFloatVector.of(new float[] { 3.0f, -1.0f, 2.0f });

        float[] hvp = MixedMode.hvp(z -> z.dot(z), x, v);

        assertArrayEquals(new float[] { 6.0f, -2.0f, 4.0f }, hvp, TOL);
    }

    @Test
    void testHvpWeightedQuadratic() {
        // f(x) = x1^2 + 3*x2^2, H = [[2, 0], [0, 6]]
        // H @ [1, 1] = [2, 6]
        IDiffVector x = AD.vector(new double[] { 1.5, -2.0 });
        IFloatVector v = IFloatVector.of(new float[] { 1.0f, 1.0f });

        // f(z) = z1^2*1 + z2^2*3 = z^2 · [1, 3]
        float[] hvp = MixedMode.hvp(
            z -> z.pow(2f).dot(AD.vector(new float[] { 1.0f, 3.0f })),
            x, v);

        assertArrayEquals(new float[] { 2.0f, 6.0f }, hvp, TOL);
    }

    @Test
    void testJvpSquare() {
        // f(x) = x^2 (element-wise), J = diag(2*x)
        // At x=[2, 3]: J = [[4, 0], [0, 6]]
        // J @ v for v=[1, 2] = [4, 12]
        IDiffVector x = AD.vector(new double[] { 2.0, 3.0 });
        IFloatVector v = IFloatVector.of(new float[] { 1.0f, 2.0f });

        float[] jvp = MixedMode.jvp(z -> z.pow(2f), x, v);

        assertArrayEquals(new float[] { 4.0f, 12.0f }, jvp, TOL);
    }

    @Test
    void testHessianDotSelf() {
        // f(x) = x·x = sum(x_i^2), H = 2I
        IDiffVector x = AD.vector(new double[] { 0.5, -1.0 });

        IFloatMatrix H = MixedMode.hessian(z -> z.dot(z), x);

        float[][] expected = {{2f, 0f}, {0f, 2f}};
        float[][] actual = H.getData();
        for (int i = 0; i < 2; i++) {
            assertArrayEquals(expected[i], actual[i], 1e-5f);
        }
    }

    @Test
    void testJacobianFullSquare() {
        // f(x) = x^2 (element-wise), J = diag(2*x)
        // At x=[2, 3]: J = [[4, 0], [0, 6]]
        IDiffVector x = AD.vector(new double[] { 2.0, 3.0 });

        IFloatMatrix J = MixedMode.jacobianFull(z -> z.pow(2f), x);

        float[][] expected = {{4f, 0f}, {0f, 6f}};
        float[][] actual = J.getData();
        assertEquals(2, actual.length);
        assertEquals(2, actual[0].length);
        for (int i = 0; i < 2; i++) {
            assertArrayEquals(expected[i], actual[i], 1e-5f);
        }
    }
}