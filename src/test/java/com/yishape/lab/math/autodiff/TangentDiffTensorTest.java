package com.yishape.lab.math.autodiff;

import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.autodiff.impl.TangentDiffTensor;
import com.yishape.lab.math.linalg.tensor.IFloatTensor;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 3b: Forward-mode AD (JVP) via TangentDiffTensor.
 */
public class TangentDiffTensorTest {

    /** Convert double[] to float[] for IFloatTensor factory methods. */
    private static float[] toF(double[] d) {
        float[] f = new float[d.length];
        for (int i = 0; i < d.length; i++) f[i] = (float) d[i];
        return f;
    }

    private TangentDiffTensor seed(double[] data, double[] tangent) {
        RereDiffTensor primal = new RereDiffTensor(data, data.length);
        IFloatTensor tan = IFloatTensor.tensor(toF(tangent), data.length);
        return TangentDiffTensor.seed(primal, tan);
    }

    private TangentDiffTensor seed2d(double[][] data, double[][] tangent) {
        int rows = data.length, cols = data[0].length;
        double[] flat = new double[rows * cols];
        for (int i = 0; i < rows; i++)
            System.arraycopy(data[i], 0, flat, i * cols, cols);
        RereDiffTensor primal = new RereDiffTensor(flat, rows, cols);
        double[] flatTan = new double[rows * cols];
        for (int i = 0; i < rows; i++)
            System.arraycopy(tangent[i], 0, flatTan, i * cols, cols);
        IFloatTensor tan = IFloatTensor.tensor(toF(flatTan), rows, cols);
        return TangentDiffTensor.seed(primal, tan);
    }

    @Test
    void testAddJVP() {
        // f(x) = x + 2, x=[1,2,3], tangent=[1,0,0]
        TangentDiffTensor x = seed(new double[]{1, 2, 3}, new double[]{1, 0, 0});
        IDiffTensor y = x.add(2);
        float[] val = y.toFloatArray();
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertArrayEquals(new float[]{3f, 4f, 5f}, val, 1e-12f);
        assertArrayEquals(new float[]{1f, 0f, 0f}, tan, 1e-12f);
    }

    @Test
    void testAddTensorJVP() {
        TangentDiffTensor x = seed(new double[]{1, 2, 3}, new double[]{1, 0, 0});
        TangentDiffTensor y = seed(new double[]{4, 5, 6}, new double[]{0, 1, 0});
        IDiffTensor z = x.add(y);
        float[] val = z.toFloatArray();
        float[] tan = ((TangentDiffTensor) z).getTangent().toFloatArray();
        assertArrayEquals(new float[]{5f, 7f, 9f}, val, 1e-12f);
        assertArrayEquals(new float[]{1f, 1f, 0f}, tan, 1e-12f);
    }

    @Test
    void testMulJVP() {
        // f = x * y, x=[1,2,3] tx=[1,0,0], y=[4,5,6] ty=[0,1,0]
        // JVP = tx*y + x*ty = [1*4+1*0, 0*5+2*1, 0*6+3*0] = [4, 2, 0]
        TangentDiffTensor x = seed(new double[]{1, 2, 3}, new double[]{1, 0, 0});
        TangentDiffTensor y = seed(new double[]{4, 5, 6}, new double[]{0, 1, 0});
        IDiffTensor z = x.mul(y);
        float[] tan = ((TangentDiffTensor) z).getTangent().toFloatArray();
        assertArrayEquals(new float[]{4f, 2f, 0f}, tan, 1e-12f);
    }

    @Test
    void testNegJVP() {
        TangentDiffTensor x = seed(new double[]{1, -2, 3}, new double[]{1, 0, -1});
        IDiffTensor y = x.neg();
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertArrayEquals(new float[]{-1f, 0f, 1f}, tan, 1e-12f);
    }

    @Test
    void testExpJVP() {
        // JVP = exp(x) * tangent
        TangentDiffTensor x = seed(new double[]{0, 1, 2}, new double[]{1, 0, -1});
        IDiffTensor y = x.exp();
        float[] val = y.toFloatArray();
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertArrayEquals(new float[]{1f, (float) Math.E, (float) (Math.E * Math.E)}, val, 1e-10f);
        assertArrayEquals(new float[]{1f, 0f, (float) (-Math.E * Math.E)}, tan, 1e-10f);
    }

    @Test
    void testReluJVP() {
        TangentDiffTensor x = seed(new double[]{-1, 0, 2, -3}, new double[]{1, 1, 1, 1});
        IDiffTensor y = x.relu();
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertArrayEquals(new float[]{0f, 0f, 1f, 0f}, tan, 1e-12f);
    }

    @Test
    void testSigmoidJVP() {
        TangentDiffTensor x = seed(new double[]{0, 1, -1}, new double[]{1, 1, 1});
        IDiffTensor y = x.sigmoid();
        float[] val = y.toFloatArray();
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        for (int i = 0; i < 3; i++) {
            double s = val[i];
            assertEquals(s * (1 - s), tan[i] / 1.0, 1e-5); // f32 precision
        }
    }

    @Test
    void testPowJVP() {
        TangentDiffTensor x = seed(new double[]{2, 3, 4}, new double[]{1, 0, -1});
        IDiffTensor y = x.pow(3);
        float[] val = y.toFloatArray();
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertArrayEquals(new float[]{8f, 27f, 64f}, val, 1e-10f);
        assertArrayEquals(new float[]{12f, 0f, -48f}, tan, 1e-10f); // n*x^(n-1)*tx
    }

    @Test
    void testSinJVP() {
        TangentDiffTensor x = seed(new double[]{0, Math.PI / 2}, new double[]{1, 1});
        IDiffTensor y = x.sin();
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertArrayEquals(new float[]{1f, 0f}, tan, 1e-5f); // f32: cos(pi/2) ≈ 0 with rounding
    }

    @Test
    void testSumJVP() {
        TangentDiffTensor x = seed(new double[]{1, 2, 3, 4}, new double[]{1, 0, -1, 0});
        IDiffTensor y = x.sum();
        float tan = ((TangentDiffTensor) y).getTangent().toFloatArray()[0];
        assertEquals(0, tan, 1e-12); // sum of tangents = 1 + 0 + (-1) + 0 = 0
    }

    @Test
    void testReshapeJVP() {
        TangentDiffTensor x = seed(new double[]{1, 2, 3, 4}, new double[]{1, 0, 0, -1});
        IDiffTensor y = x.reshape(2, 2);
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertArrayEquals(new float[]{1f, 0f, 0f, -1f}, tan, 1e-12f);
    }

    @Test
    void testPermuteJVP() {
        // 2x3 tensor
        double[][] data = {{1, 2, 3}, {4, 5, 6}};
        double[][] td = {{1, 0, 0}, {0, -1, 0}};
        TangentDiffTensor x = seed2d(data, td);
        // Permute to 3x2
        IDiffTensor y = x.permute(1, 0);
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        // Permute to 3x2: flat order [0][0]=1, [0][1]=4, [1][0]=2, [1][1]=5, [2][0]=3, [2][1]=6
        // Tangent permuted same way: [1,0,0,-1,0,0]
        assertArrayEquals(new float[]{1f, 0f, 0f, -1f, 0f, 0f}, tan, 1e-12f);
    }

    @Test
    void testMmulJVP() {
        // A=[2x3], B=[3x2], tangent on A only
        double[][] aData = {{1, 2, 3}, {4, 5, 6}};
        double[][] aTan = {{1, 0, 0}, {0, 0, 0}}; // only first row of A changes
        TangentDiffTensor a = seed2d(aData, aTan);
        double[][] bData = {{7, 8}, {9, 10}, {11, 12}};
        double[] bFlat = {7, 8, 9, 10, 11, 12};
        RereDiffTensor b = new RereDiffTensor(bFlat, 3, 2);
        IFloatTensor bTan = IFloatTensor.zeros(3, 2);
        TangentDiffTensor bTanWrap = TangentDiffTensor.seed(b, bTan);

        IDiffTensor c = a.mmul(bTanWrap);
        float[] cTan = ((TangentDiffTensor) c).getTangent().toFloatArray();
        // dA*B = [[1,0,0]*B = [7,8]; [0,0,0]*B = [0,0]]
        assertEquals(7, cTan[0], 1e-10);
        assertEquals(8, cTan[1], 1e-10);
        assertEquals(0, cTan[2], 1e-10);
        assertEquals(0, cTan[3], 1e-10);
    }

    @Test
    void testSoftmaxJVP() {
        // Softmax derivative: s_i*(delta_ij - s_j)
        // For tangent = [1,0,0] at x=[0,0,0], softmax=[1/3,1/3,1/3]
        // JVP_i = s_i*(t_i - sum(s_j*t_j)) = (1/3)*(1 - 1/3) = 2/9 for i=0
        //       = (1/3)*(0 - 1/3) = -1/9 for i=1,2
        TangentDiffTensor x = seed(new double[]{0, 0, 0}, new double[]{1, 0, 0});
        IDiffTensor y = x.softmax(0);
        float[] val = y.toFloatArray();
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        float s = 1.0f / 3;
        assertArrayEquals(new float[]{s, s, s}, val, 1e-10f);
        assertArrayEquals(new float[]{s * (1 - s), -s * s, -s * s}, tan, 1e-10f);
    }

    @Test
    void testDivJVP() {
        TangentDiffTensor x = seed(new double[]{10, 20, 30}, new double[]{1, 0, -1});
        TangentDiffTensor y = seed(new double[]{2, 4, 5}, new double[]{0, 1, 0});
        IDiffTensor z = x.div(y);
        float[] val = z.toFloatArray();
        float[] tan = ((TangentDiffTensor) z).getTangent().toFloatArray();
        // val = [5, 5, 6]
        assertArrayEquals(new float[]{5f, 5f, 6f}, val, 1e-10f);
        // JVP_i = (tx_i*y_i - x_i*ty_i)/y_i^2
        // i=0: (1*2 - 10*0)/4 = 0.5
        // i=1: (0*4 - 20*1)/16 = -1.25
        // i=2: (-1*5 - 30*0)/25 = -0.2
        assertArrayEquals(new float[]{0.5f, -1.25f, -0.2f}, tan, 1e-10f);
    }

    @Test
    void testLogSoftmaxJVP() {
        // log_softmax(x) = x_i - log(sum(exp(x)))
        // JVP = t_i - softmax_i * sum(t)
        TangentDiffTensor x = seed(new double[]{0, 0, 0}, new double[]{1, 0, 0});
        IDiffTensor y = x.logSoftmax(0);
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        float s = 1.0f / 3;
        // JVP = t_i - s_i * sum(t) = [1 - s, 0 - s, 0 - s] = [2/3, -1/3, -1/3]
        assertArrayEquals(new float[]{(float) (2.0 / 3), (float) (-1.0 / 3), (float) (-1.0 / 3)}, tan, 1e-5f); // f32 precision
    }

    @Test
    void testSquareJVP() {
        TangentDiffTensor x = seed(new double[]{1, 2, 3}, new double[]{1, 0, -1});
        IDiffTensor y = x.square();
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertArrayEquals(new float[]{2f, 0f, -6f}, tan, 1e-10f); // 2*x*tx
    }

    @Test
    void testClampJVP() {
        TangentDiffTensor x = seed(new double[]{-1, 0, 1, 2}, new double[]{1, 1, 1, 1});
        IDiffTensor y = x.clamp(0, 1);
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        // derivative is 1 for x in [0,1], 0 outside
        assertArrayEquals(new float[]{0f, 1f, 1f, 0f}, tan, 1e-12f);
    }

    @Test
    void testGatherJVP() {
        TangentDiffTensor x = seed(new double[]{10, 20, 30, 40}, new double[]{1, 0, 0, -1});
        IFloatTensor idx = IFloatTensor.tensor(new float[]{0f, 2f}, 2);
        IDiffTensor y = x.gather(0, idx);
        float[] val = y.toFloatArray();
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertArrayEquals(new float[]{10f, 30f}, val, 1e-12f);
        assertArrayEquals(new float[]{1f, 0f}, tan, 1e-12f);
    }

    @Test
    void testMeanJVP() {
        TangentDiffTensor x = seed(new double[]{1, 2, 3, 4}, new double[]{2, 0, -2, 0});
        x = (TangentDiffTensor) x.reshape(2, 2);
        IDiffTensor y = x.mean(1, false);
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        // mean of [2,0] = 1, mean of [-2,0] = -1
        assertArrayEquals(new float[]{1f, -1f}, tan, 1e-12f);
    }

    @Test
    void testSqueezeUnsqueezeJVP() {
        TangentDiffTensor x = seed(new double[]{1, 2, 3, 4}, new double[]{1, 0, -1, 0});
        IDiffTensor y = x.reshape(2, 2);
        IDiffTensor z = ((TangentDiffTensor) y).unsqueeze(0);
        float[] tan = ((TangentDiffTensor) z).getTangent().toFloatArray();
        assertArrayEquals(new float[]{1f, 0f, -1f, 0f}, tan, 1e-12f);

        IDiffTensor w = ((TangentDiffTensor) z).squeeze(0);
        tan = ((TangentDiffTensor) w).getTangent().toFloatArray();
        assertArrayEquals(new float[]{1f, 0f, -1f, 0f}, tan, 1e-12f);
    }

    @Test
    void testCatJVP() {
        TangentDiffTensor a = seed(new double[]{1, 2}, new double[]{1, 0});
        TangentDiffTensor b = seed(new double[]{3, 4}, new double[]{0, -1});
        IDiffTensor c = a.cat(0, b);
        float[] tan = ((TangentDiffTensor) c).getTangent().toFloatArray();
        assertArrayEquals(new float[]{1f, 0f, 0f, -1f}, tan, 1e-12f);
    }

    @Test
    void testStackJVP() {
        TangentDiffTensor a = seed(new double[]{1, 2}, new double[]{1, 0});
        TangentDiffTensor b = seed(new double[]{3, 4}, new double[]{0, -1});
        IDiffTensor c = a.stack(0, b);
        float[] tan = ((TangentDiffTensor) c).getTangent().toFloatArray();
        // stack makes 2x2, row 0 = a, row 1 = b
        assertArrayEquals(new float[]{1f, 0f, 0f, -1f}, tan, 1e-12f);
    }

    @Test
    void testTanhJVP() {
        TangentDiffTensor x = seed(new double[]{0, 1, -1}, new double[]{1, 1, 1});
        IDiffTensor y = x.tanh();
        float[] val = y.toFloatArray();
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        for (int i = 0; i < 3; i++) {
            double t = val[i];
            assertEquals(1 - t * t, tan[i], 1e-5); // f32: sech^2 precision
        }
    }

    @Test
    void testSubtractJVP() {
        TangentDiffTensor x = seed(new double[]{5, 10, 15}, new double[]{1, 0, 0});
        TangentDiffTensor y = seed(new double[]{1, 2, 3}, new double[]{0, 1, 0});
        IDiffTensor z = x.sub(y);
        float[] tan = ((TangentDiffTensor) z).getTangent().toFloatArray();
        assertArrayEquals(new float[]{1f, -1f, 0f}, tan, 1e-12f);
    }

    @Test
    void testMaxDimJVP() {
        // x = [[1, 5, 2], [3, 0, 4]], max along dim=1 → [5, 4]
        // tangent = [[1, 0, 0], [0, 0, -1]]
        double[][] data = {{1, 5, 2}, {3, 0, 4}};
        double[][] td = {{1, 0, 0}, {0, 0, -1}};
        TangentDiffTensor x = seed2d(data, td);
        IDiffTensor y = x.max(1, false);
        float[] val = y.toFloatArray();
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertArrayEquals(new float[]{5f, 4f}, val, 1e-12f);
        // tangent should be picked at max positions: 0 (pos of 5), -1 (pos of 4)
        assertArrayEquals(new float[]{0f, -1f}, tan, 1e-12f);
    }

    @Test
    void testRsubJVP() {
        TangentDiffTensor x = seed(new double[]{1, 2, 3}, new double[]{1, 0, -1});
        IDiffTensor y = x.rsub(10); // 10 - x
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertArrayEquals(new float[]{-1f, 0f, 1f}, tan, 1e-12f); // -tx
    }

    @Test
    void testReciprocalJVP() {
        TangentDiffTensor x = seed(new double[]{2, 4, 5}, new double[]{1, 0, -1});
        IDiffTensor y = x.reciprocal();
        float[] val = y.toFloatArray();
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        // val = [0.5, 0.25, 0.2], JVP = -tx/x^2
        assertEquals(-1.0 / 4, tan[0], 1e-5); // f32 precision
        assertEquals(0, tan[1], 1e-5); // f32 precision
        assertEquals(1.0 / 25, tan[2], 1e-5); // f32 precision
    }

    @Test
    void testNormalizeJVP() {
        // normalize(p=2, dim) — tangent is not affected (simplified)
        TangentDiffTensor x = seed(new double[]{1, 2, 3, 4}, new double[]{1, 0, 0, -1});
        IDiffTensor y = x.normalize(2, 0);
        // Just verify it doesn't crash and preserves primal dimensions
        assertNotNull(y);
        assertEquals(4, y.totalSize());
    }

    @Test
    void testLayerNormJVP() {
        // Simple layer norm: 2 rows, 2 features each
        TangentDiffTensor x = seed(new double[]{1, 2, 3, 4}, new double[]{1, 0, 0, -1});
        x = (TangentDiffTensor) x.reshape(2, 2);
        RereDiffTensor gamma = new RereDiffTensor(new double[]{1, 1}, 2);
        RereDiffTensor beta = new RereDiffTensor(new double[]{0, 0}, 2);
        TangentDiffTensor gTan = TangentDiffTensor.seed(gamma, IFloatTensor.zeros(2));
        TangentDiffTensor bTan = TangentDiffTensor.seed(beta, IFloatTensor.zeros(2));

        IDiffTensor y = x.layerNorm(gTan, bTan, 1e-5f);
        assertNotNull(y);
        assertEquals(4, y.totalSize());
    }

    @Test
    void testWhereJVP() {
        TangentDiffTensor x = seed(new double[]{1, 2, 3}, new double[]{1, 0, -1});
        TangentDiffTensor y = seed(new double[]{10, 20, 30}, new double[]{0, 1, 0});
        IFloatTensor cond = IFloatTensor.tensor(new float[]{1f, 0f, 1f}, 3);
        IDiffTensor z = x.where(cond, y);
        float[] val = z.toFloatArray();
        float[] tan = ((TangentDiffTensor) z).getTangent().toFloatArray();
        assertArrayEquals(new float[]{1f, 20f, 3f}, val, 1e-12f);
        assertArrayEquals(new float[]{1f, 1f, -1f}, tan, 1e-12f);
    }

    @Test
    void testPadJVP() {
        TangentDiffTensor x = seed(new double[]{1, 2, 3}, new double[]{1, 0, -1});
        IDiffTensor y = x.pad(new int[][]{{1, 1}}, "constant", 0);
        float[] val = y.toFloatArray();
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertEquals(5, val.length);
        assertEquals(0, val[0], 1e-12);
        assertEquals(1, val[1], 1e-12);
        // Tangent padded with zeros
        assertEquals(0, tan[0], 1e-12);
        assertEquals(1, tan[1], 1e-12);
        assertEquals(0, tan[2], 1e-12);
        assertEquals(-1, tan[3], 1e-12);
        assertEquals(0, tan[4], 1e-12);
    }

    @Test
    void testGeluJVP() {
        // gelu derivative: check it runs and matches expected at known values
        TangentDiffTensor x = seed(new double[]{0, 1, -1}, new double[]{1, 0, 0});
        IDiffTensor y = x.gelu();
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        // at x=0: gelu'(0) ≈ 0.5 * (1+tanh(0)) = 0.5, JVP = 0.5 * 1 = 0.5
        assertTrue(tan[0] >= 0.49 && tan[0] <= 0.51);
        assertEquals(0.0, tan[1], 1e-12); // tangent is 0, so JVP is 0
        assertEquals(0.0, tan[2], 1e-12); // tangent is 0, so JVP is 0
    }

    @Test
    void testBroadcastToJVP() {
        TangentDiffTensor x = seed(new double[]{1, 2, 3}, new double[]{1, 0, -1});
        x = (TangentDiffTensor) x.reshape(1, 3);
        IDiffTensor y = x.broadcastTo(2, 3);
        float[] val = y.toFloatArray();
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertArrayEquals(new float[]{1f, 2f, 3f, 1f, 2f, 3f}, val, 1e-12f);
        // tangent broadcasts same way
        assertArrayEquals(new float[]{1f, 0f, -1f, 1f, 0f, -1f}, tan, 1e-12f);
    }

    @Test
    void testInplaceAddJVP() {
        TangentDiffTensor x = seed(new double[]{1, 2, 3}, new double[]{1, 0, -1});
        TangentDiffTensor y = seed(new double[]{10, 20, 30}, new double[]{0, 1, 0});
        x.add_(y);
        float[] val = x.toFloatArray();
        float[] tan = x.getTangent().toFloatArray();
        assertArrayEquals(new float[]{11f, 22f, 33f}, val, 1e-12f);
        assertArrayEquals(new float[]{1f, 1f, -1f}, tan, 1e-12f);
    }

    @Test
    void testScatterAddJVP() {
        TangentDiffTensor x = seed(new double[]{1, 2, 3, 4}, new double[]{1, 0, 0, -1});
        IFloatTensor idx = IFloatTensor.tensor(new float[]{0f, 2f}, 2);
        TangentDiffTensor src = seed(new double[]{10, 20}, new double[]{0, 1});
        IDiffTensor y = x.scatterAdd(0, idx, src);
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        // scatter-add on tangent: tangent[idx] += srcTan
        assertArrayEquals(new float[]{1f, 0f, 1f, -1f}, tan, 1e-12f);
    }

    @Test
    void testJVPagainstFiniteDifferences() {
        // Verify JVP matches centered finite differences for a few functions
        java.util.function.BiFunction<double[], double[], Boolean> checkJVP =
            (data, tdir) -> {
                TangentDiffTensor x = seed(data, tdir);
                RereDiffTensor xPlain = new RereDiffTensor(data.clone(), data.length);
                xPlain.setRequiresGrad(true);

                // f(x) = sum(relu(x).exp())
                IDiffTensor y = x.relu().exp().sum();
                float jvp = ((TangentDiffTensor) y).getTangent().toFloatArray()[0];

                // finite difference: (f(x+h*v) - f(x-h*v)) / (2h)
                double h = 1e-2; // f32: large enough to avoid cancellation in finite diff
                double[] xph = new double[data.length];
                double[] xmh = new double[data.length];
                for (int i = 0; i < data.length; i++) {
                    xph[i] = data[i] + h * tdir[i];
                    xmh[i] = data[i] - h * tdir[i];
                }
                double fwd = new RereDiffTensor(xph, data.length).relu().exp().sumAll();
                double bwd = new RereDiffTensor(xmh, data.length).relu().exp().sumAll();
                double fdJvp = (fwd - bwd) / (2 * h);

                return Math.abs(jvp - fdJvp) < 1e-4; // f32: JVP vs finite-difference tolerance
            };

        assertTrue(checkJVP.apply(new double[]{0.5, 1, -1, 2}, new double[]{1, 0, 0, 0}));
        assertTrue(checkJVP.apply(new double[]{0.5, 1, -1, 2}, new double[]{0, 0, 1, 0}));
        assertTrue(checkJVP.apply(new double[]{0.5, 1, -1, 2}, new double[]{0.5, 0.5, 0.5, 0.5}));
    }

    @Test
    void testSelectJVP() {
        TangentDiffTensor x = seed(new double[]{10, 20, 30, 40, 50}, new double[]{1, 0, -1, 0, 0});
        IDiffTensor y = x.select(0, 2);
        float val = y.toFloatArray()[0];
        float tan = ((TangentDiffTensor) y).getTangent().toFloatArray()[0];
        assertEquals(30, val, 1e-12);
        assertEquals(-1, tan, 1e-12);
    }

    @Test
    void testSiluJVP() {
        TangentDiffTensor x = seed(new double[]{-2, 0, 2}, new double[]{1, 1, 1});
        IDiffTensor y = x.silu();
        // silu(x) = x * sigmoid(x)
        // derivative = sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x))
        assertNotNull(y);
        assertEquals(3, y.totalSize());
    }

    // ── Defensive JVP correctness tests (regression: all returning zeros previously) ──

    @Test
    void testAvgPool2dJvpNonZero() {
        // avgPool2d is linear: JVP = avgPool2d(tangent). Verify tangent ≠ 0.
        // NHWC input [1, H=2, W=4, C=1].
        double[] data = new double[]{1, 2, 3, 4, 5, 6, 7, 8};
        double[] tang = new double[]{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
        RereDiffTensor primal = new RereDiffTensor(data, 1, 2, 4, 1);
        IFloatTensor tan = IFloatTensor.tensor(toF(tang), 1, 2, 4, 1);
        TangentDiffTensor x = TangentDiffTensor.seed(primal, tan);
        IDiffTensor y = x.avgPool2d(1, 3, 1, 0);
        float[] jvp = ((TangentDiffTensor) y).getTangent().toFloatArray();
        // avgPool2d kernel 1x3 on NHWC [1,2,4,1] → [1,2,2,1] output
        assertEquals(4, jvp.length);
        boolean allZero = true;
        for (double v : jvp) { if (v != 0) { allZero = false; break; } }
        assertFalse(allZero, "avgPool2d JVP must not be all-zeros");
    }

    @Test
    void testMaxPool2dJvpNonZero() {
        // NHWC input [1, H=2, W=4, C=1].
        double[] data = new double[]{1, 3, 2, 4, 5, 7, 6, 8};
        double[] tang = new double[]{0.1, 0.3, 0.2, 0.4, 0.5, 0.7, 0.6, 0.8};
        RereDiffTensor primal = new RereDiffTensor(data, 1, 2, 4, 1);
        IFloatTensor tan = IFloatTensor.tensor(toF(tang), 1, 2, 4, 1);
        TangentDiffTensor x = TangentDiffTensor.seed(primal, tan);
        IDiffTensor y = x.maxPool2d(1, 3, 1, 0);
        float[] jvp = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertEquals(4, jvp.length);
        boolean allZero = true;
        for (double v : jvp) { if (v != 0) { allZero = false; break; } }
        assertFalse(allZero, "maxPool2d JVP must not be all-zeros");
    }

    @Test
    void testBatchNormJvpNonZero() {
        // [batch=3, features=2] shape
        double[] data = new double[]{1, 4, 2, 5, 3, 6};
        double[] tang = new double[]{0.1, 0.4, 0.2, 0.5, 0.3, 0.6};
        double[] gamma = new double[]{1, 1};
        double[] beta = new double[]{0, 0};
        RereDiffTensor primal = new RereDiffTensor(data, 3, 2);
        IFloatTensor tan = IFloatTensor.tensor(toF(tang), 3, 2);
        IFloatTensor gTan = IFloatTensor.tensor(new float[]{0f, 0f}, 2);
        IFloatTensor bTan = IFloatTensor.tensor(new float[]{0f, 0f}, 2);
        RereDiffTensor gPrimal = new RereDiffTensor(gamma, 2);
        RereDiffTensor bPrimal = new RereDiffTensor(beta, 2);
        TangentDiffTensor x = TangentDiffTensor.seed(primal, tan);
        TangentDiffTensor g = TangentDiffTensor.seed(gPrimal, gTan);
        TangentDiffTensor b = TangentDiffTensor.seed(bPrimal, bTan);
        IDiffTensor y = x.batchNorm(g, b, 1e-5f);
        float[] jvp = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertEquals(6, jvp.length);
        boolean allZero = true;
        for (double v : jvp) { if (v != 0) { allZero = false; break; } }
        assertFalse(allZero, "batchNorm JVP must not be all-zeros");
    }

    @Test
    void testInstanceNormJvpNonZero() {
        // NHWC [N=1, H=2, W=2, C=2] — channel is the LAST dim (C=2 matches gamma)
        double[] data = new double[]{1, 2, 3, 4, 5, 6, 7, 8};
        double[] tang = new double[]{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
        double[] gamma = new double[]{1, 1};
        RereDiffTensor primal = new RereDiffTensor(data, 1, 2, 2, 2);
        IFloatTensor tan = IFloatTensor.tensor(toF(tang), 1, 2, 2, 2);
        IFloatTensor gTan = IFloatTensor.tensor(new float[]{0f, 0f}, 2);
        RereDiffTensor gPrimal = new RereDiffTensor(gamma, 2);
        TangentDiffTensor x = TangentDiffTensor.seed(primal, tan);
        TangentDiffTensor g = TangentDiffTensor.seed(gPrimal, gTan);
        IDiffTensor y = x.instanceNorm(g, null, 1e-5f);
        float[] jvp = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertEquals(8, jvp.length);
        boolean allZero = true;
        for (double v : jvp) { if (v != 0) { allZero = false; break; } }
        assertFalse(allZero, "instanceNorm JVP must not be all-zeros");
    }

    @Test
    void testGroupNormJvpNonZero() {
        // NHWC [N=1, H=2, W=1, C=4] with numGroups=2 → 2 groups of 2 channels each
        // (channel = LAST dim: C=4 matches the size-4 gamma)
        double[] data = new double[]{1, 2, 3, 4, 5, 6, 7, 8};
        double[] tang = new double[]{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
        double[] gamma = new double[]{1, 1, 1, 1};
        RereDiffTensor primal = new RereDiffTensor(data, 1, 2, 1, 4);
        IFloatTensor tan = IFloatTensor.tensor(toF(tang), 1, 2, 1, 4);
        IFloatTensor gTan = IFloatTensor.tensor(new float[]{0f, 0f, 0f, 0f}, 4);
        RereDiffTensor gPrimal = new RereDiffTensor(gamma, 4);
        TangentDiffTensor x = TangentDiffTensor.seed(primal, tan);
        TangentDiffTensor g = TangentDiffTensor.seed(gPrimal, gTan);
        IDiffTensor y = x.groupNorm(2, g, null, 1e-5f);
        float[] jvp = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertEquals(8, jvp.length);
        boolean allZero = true;
        for (double v : jvp) { if (v != 0) { allZero = false; break; } }
        assertFalse(allZero, "groupNorm JVP must not be all-zeros");
    }

    @Test
    void testInterpolateBilinearJvpNonZero() {
        // interpolate is linear: JVP = interpolate(tangent). Verify bilinear mode.
        // NHWC input [1,4,4,1] -> scaleFactor=0.5 -> output [1,2,2,1]
        double[] data = new double[]{
             1,  2,  3,  4,
             5,  6,  7,  8,
             9, 10, 11, 12,
            13, 14, 15, 16
        };
        double[] tang = new double[]{
            0.1, 0.2, 0.3, 0.4,
            0.5, 0.6, 0.7, 0.8,
            0.9, 1.0, 1.1, 1.2,
            1.3, 1.4, 1.5, 1.6
        };
        RereDiffTensor primal = new RereDiffTensor(data, 1, 4, 4, 1);
        IFloatTensor tan = IFloatTensor.tensor(toF(tang), 1, 4, 4, 1);
        TangentDiffTensor x = TangentDiffTensor.seed(primal, tan);
        IDiffTensor y = x.interpolate(0.5f, "bilinear");
        float[] jvp = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertEquals(4, jvp.length, "output should be [1,2,2,1] = 4 elements");
        // Each output pixel averages 4 tangent elements with equal weight (0.25 each)
        // JVP[0,0] = 0.25*(0.1+0.2+0.5+0.6) = 0.35
        // JVP[0,1] = 0.25*(0.3+0.4+0.7+0.8) = 0.55
        // JVP[1,0] = 0.25*(0.9+1.0+1.3+1.4) = 1.15
        // JVP[1,1] = 0.25*(1.1+1.2+1.5+1.6) = 1.35
        assertEquals(0.35, jvp[0], 1e-5); // f32 precision
        assertEquals(0.55, jvp[1], 1e-5);
        assertEquals(1.15, jvp[2], 1e-5);
        assertEquals(1.35, jvp[3], 1e-5);
    }

    @Test
    void testInterpolateNearestJvpNonZero() {
        // nearest mode: JVP = nearest(tangent). scaleFactor=2.0 on NHWC [1,2,2,1] -> [1,4,4,1]
        double[] data = new double[]{1, 2, 3, 4};
        double[] tang = new double[]{0.1, 0.2, 0.3, 0.4};
        RereDiffTensor primal = new RereDiffTensor(data, 1, 2, 2, 1);
        IFloatTensor tan = IFloatTensor.tensor(toF(tang), 1, 2, 2, 1);
        TangentDiffTensor x = TangentDiffTensor.seed(primal, tan);
        IDiffTensor y = x.interpolate(2.0f, "nearest");
        float[] jvp = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertEquals(16, jvp.length, "output should be [1,4,4,1] = 16 elements");
        boolean allZero = true;
        for (double v : jvp) { if (v != 0) { allZero = false; break; } }
        assertFalse(allZero, "interpolate nearest JVP must not be all-zeros");
    }

    @Test
    void testSmoothL1LossJvp() {
        // JVP of smoothL1Loss = dot(grad_input, tangent_input) + dot(grad_target, tangent_target)
        double[] data = new double[]{1.0, 2.0, 3.0, 4.0};
        double[] tang = new double[]{0.1, 0.2, 0.3, 0.4};
        double[] targetData = new double[]{0.5, 1.5, 2.5, 3.5};
        double[] targetTang = new double[]{0.05, 0.15, 0.25, 0.35};
        RereDiffTensor primal = new RereDiffTensor(data, 4);
        RereDiffTensor targetPrimal = new RereDiffTensor(targetData, 4);
        IFloatTensor tan = IFloatTensor.tensor(toF(tang), 4);
        IFloatTensor tTan = IFloatTensor.tensor(toF(targetTang), 4);
        TangentDiffTensor x = TangentDiffTensor.seed(primal, tan);
        TangentDiffTensor t = TangentDiffTensor.seed(targetPrimal, tTan);
        IDiffTensor y = x.smoothL1Loss(t, 1.0f);
        float[] jvp = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertEquals(1, jvp.length, "loss output is scalar");
        assertNotEquals(0.0, jvp[0], 1e-15, "smoothL1Loss JVP must not be zero");
    }

    @Test
    void testBceLossJvp() {
        // sigmoid outputs for BCE
        double[] data = new double[]{0.8, 0.2, 0.6, 0.4};
        double[] tang = new double[]{0.1, 0.0, 0.0, 0.0};
        double[] targetData = new double[]{1.0, 0.0, 1.0, 0.0};
        double[] targetTang = new double[]{0.0, 0.0, 0.0, 0.0};
        RereDiffTensor primal = new RereDiffTensor(data, 4);
        RereDiffTensor targetPrimal = new RereDiffTensor(targetData, 4);
        IFloatTensor tan = IFloatTensor.tensor(toF(tang), 4);
        IFloatTensor tTan = IFloatTensor.tensor(toF(targetTang), 4);
        TangentDiffTensor x = TangentDiffTensor.seed(primal, tan);
        TangentDiffTensor t = TangentDiffTensor.seed(targetPrimal, tTan);
        IDiffTensor y = x.bceLoss(t);
        float[] jvp = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertEquals(1, jvp.length);
        assertNotEquals(0.0, jvp[0], 1e-15, "bceLoss JVP must not be zero");
    }

    @Test
    void testNllLossJvp() {
        // log-softmax outputs for NLL
        double[] data = new double[]{
            -0.2, -1.5, -2.0,  // class 0 highest
            -2.0, -0.3, -1.5,  // class 1 highest
        };
        double[] tang = new double[]{
            0.1, 0.0, 0.0,
            0.0, 0.1, 0.0,
        };
        // target: class indices (0, 1)
        double[] targetData = new double[]{0.0, 1.0};
        double[] targetTang = new double[]{0.0, 0.0};
        RereDiffTensor primal = new RereDiffTensor(data, 2, 3);
        RereDiffTensor targetPrimal = new RereDiffTensor(targetData, 2);
        IFloatTensor tan = IFloatTensor.tensor(toF(tang), 2, 3);
        IFloatTensor tTan = IFloatTensor.tensor(toF(targetTang), 2);
        TangentDiffTensor x = TangentDiffTensor.seed(primal, tan);
        TangentDiffTensor t = TangentDiffTensor.seed(targetPrimal, tTan);
        IDiffTensor y = x.nllLoss(t, 1);
        float[] jvp = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertEquals(1, jvp.length);
        assertNotEquals(0.0, jvp[0], 1e-15, "nllLoss JVP must not be zero");
    }

    @Test
    void testDepthwiseConv1dJvpNonZero() {
        // depthwiseConv1d is bilinear: JVP = conv1d(tangent_input, weight) + conv1d(input, tangent_weight)
        // NHWC-1D input [N=1, L=5, C=2], weight [K=3, C=2] (tap order k*C+c)
        double[] data = new double[]{
            1, 2,  // (t0,c0) (t0,c1)
            2, 3,
            3, 4,
            4, 5,
            5, 6
        };
        double[] tang = new double[]{
            0.1, 0.6,
            0.2, 0.7,
            0.3, 0.8,
            0.4, 0.9,
            0.5, 1.0
        };
        double[] weightData = new double[]{
            1, 0,   // k0: c0, c1
            0, 1,   // k1
            -1, 0   // k2
        };
        double[] weightTang = new double[]{
            0.1, 0.4,
            0.2, 0.5,
            0.3, 0.6
        };
        RereDiffTensor primal = new RereDiffTensor(data, 1, 5, 2);
        RereDiffTensor weightPrimal = new RereDiffTensor(weightData, 3, 2);
        IFloatTensor tan = IFloatTensor.tensor(toF(tang), 1, 5, 2);
        IFloatTensor wTan = IFloatTensor.tensor(toF(weightTang), 3, 2);
        TangentDiffTensor x = TangentDiffTensor.seed(primal, tan);
        TangentDiffTensor w = TangentDiffTensor.seed(weightPrimal, wTan);
        IDiffTensor y = x.depthwiseConv1d(w, 1, 0);
        float[] jvp = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertEquals(6, jvp.length, "output [1,3,2] = 6 elements");
        boolean allZero = true;
        for (double v : jvp) { if (v != 0) { allZero = false; break; } }
        assertFalse(allZero, "depthwiseConv1d JVP must not be all-zeros");
    }

    @Test
    void testGridSampleJvpNonZero() {
        // gridSample is linear in input: JVP = gridSample(tangent, grid). bilinear mode.
        // NHWC input [1,4,4,1], grid [1,2,2,2] (identity + offset)
        double[] data = new double[]{
             1,  2,  3,  4,
             5,  6,  7,  8,
             9, 10, 11, 12,
            13, 14, 15, 16
        };
        double[] tang = new double[]{
            0.1, 0.2, 0.3, 0.4,
            0.5, 0.6, 0.7, 0.8,
            0.9, 1.0, 1.1, 1.2,
            1.3, 1.4, 1.5, 1.6
        };
        // grid: identity mapping (no change) for 2x2 output
        // grid[n,oh,ow,:] = normalized coord [-1,1]
        // For oh=0,ow=0: px=-1,py=-1 (top-left corner)
        // For oh=0,ow=1: px=1,py=-1 (top-right corner)
        // etc.
        double[] gridData = new double[]{
            -1, -1,   1, -1,
            -1,  1,   1,  1,
        };
        RereDiffTensor primal = new RereDiffTensor(data, 1, 4, 4, 1);
        RereDiffTensor gridPrimal = new RereDiffTensor(gridData, 1, 2, 2, 2);
        IFloatTensor tan = IFloatTensor.tensor(toF(tang), 1, 4, 4, 1);
        TangentDiffTensor x = TangentDiffTensor.seed(primal, tan);
        IDiffTensor y = x.gridSample(gridPrimal, "bilinear", "zeros");
        float[] jvp = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertEquals(4, jvp.length, "output [1,2,2,1] = 4 elements");
        boolean allZero = true;
        for (double v : jvp) { if (v != 0) { allZero = false; break; } }
        assertFalse(allZero, "gridSample JVP must not be all-zeros");
    }

    @Test
    void testConv2dJvpNonZero() {
        // conv2d is bilinear: JVP = conv2d(tangent_input, weight) + conv2d(input, tangent_weight) + tangent_bias
        // NHWC contract: input [N,H,W,C]=[1,2,2,2], weight [M,kH,kW,C]=[2,1,1,2]
        // = 1x1 conv with 2→2 channels
        double[] data = new double[]{
            1, 2,   3, 4,     // row h=0: (w0,c0/c1)=1/2, (w1,c0/c1)=3/4
            5, 6,   7, 8      // row h=1: (w0,c0/c1)=5/6, (w1,c0/c1)=7/8
        };
        double[] tang = new double[]{
            0.1, 0.2,  0.3, 0.4,
            0.5, 0.6,  0.7, 0.8
        };
        // weight [2,1,1,2] (NHWC: [M,kH,kW,C]) = 4 elements, flat (m,c)
        double[] weightData = new double[]{1, 0,  0, 1};
        double[] weightTang = new double[]{0.1, 0.2,  0.3, 0.4};
        double[] biasData = new double[]{0.5, -0.5};
        double[] biasTang = new double[]{0.1, 0.2};
        RereDiffTensor primal = new RereDiffTensor(data, 1, 2, 2, 2);
        RereDiffTensor weightPrimal = new RereDiffTensor(weightData, 2, 1, 1, 2);
        RereDiffTensor biasPrimal = new RereDiffTensor(biasData, 2);
        IFloatTensor tan = IFloatTensor.tensor(toF(tang), 1, 2, 2, 2);
        IFloatTensor wTan = IFloatTensor.tensor(toF(weightTang), 2, 1, 1, 2);
        IFloatTensor bTan = IFloatTensor.tensor(toF(biasTang), 2);
        TangentDiffTensor x = TangentDiffTensor.seed(primal, tan);
        TangentDiffTensor w = TangentDiffTensor.seed(weightPrimal, wTan);
        TangentDiffTensor b = TangentDiffTensor.seed(biasPrimal, bTan);
        IDiffTensor y = x.conv2d(w, b, 1, 0, 1);
        float[] jvp = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertTrue(jvp.length > 0, "output must have elements");
        boolean allZero = true;
        for (double v : jvp) { if (v != 0) { allZero = false; break; } }
        assertFalse(allZero, "conv2d JVP must not be all-zeros");
    }

    @Test
    void testAttentionJvpNonZero() {
        // attention is linear in V: JVP_V = attention(Q, K, tangent_V)
        // Q/K tangents deferred (require softmax JVP). Verify V-tangent contribution.
        // [batch=1, seq=2, dim=2] for Q, K, V
        double[] qData = new double[]{1, 0,  0, 1};
        double[] qTang = new double[]{0, 0,  0, 0};  // zero Q tangent
        double[] kData = new double[]{1, 0,  0, 1};
        double[] kTang = new double[]{0, 0,  0, 0};  // zero K tangent
        double[] vData = new double[]{1, 2,  3, 4};
        double[] vTang = new double[]{0.1, 0.2,  0.3, 0.4};  // non-zero V tangent
        RereDiffTensor qPrimal = new RereDiffTensor(qData, 1, 2, 2);
        RereDiffTensor kPrimal = new RereDiffTensor(kData, 1, 2, 2);
        RereDiffTensor vPrimal = new RereDiffTensor(vData, 1, 2, 2);
        IFloatTensor qTan = IFloatTensor.tensor(toF(qTang), 1, 2, 2);
        IFloatTensor kTan = IFloatTensor.tensor(toF(kTang), 1, 2, 2);
        IFloatTensor vTan = IFloatTensor.tensor(toF(vTang), 1, 2, 2);
        TangentDiffTensor q = TangentDiffTensor.seed(qPrimal, qTan);
        TangentDiffTensor k = TangentDiffTensor.seed(kPrimal, kTan);
        TangentDiffTensor v = TangentDiffTensor.seed(vPrimal, vTan);
        IDiffTensor y = q.scaledDotProductAttention(k, v, null, 0.0f);
        float[] jvp = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertTrue(jvp.length > 0, "output must have elements");
        boolean allZero = true;
        for (double vv : jvp) { if (vv != 0) { allZero = false; break; } }
        assertFalse(allZero, "attention JVP must not be all-zeros (V tangent is linear)");
    }

    /**
     * M16 regression: a reverse-mode leaf (requiresGrad=true, no tangent) passed
     * as the constant operand to {@code mmul} would have its derivative
     * silently dropped (∂other=0), returning a wrong JVP. The guard must refuse
     * it instead. The fix path is to wrap the operand in a TangentDiffTensor.
     */
    @Test
    void mmul_constantBranchOperandRequiringGrad_throws() {
        double[][] aData = {{1, 2, 3}, {4, 5, 6}};
        double[][] aTan = {{1, 0, 0}, {0, 0, 0}};
        TangentDiffTensor a = seed2d(aData, aTan);
        // Plain differentiable leaf (requiresGrad defaults true), NOT wrapped in
        // a TangentDiffTensor — so it lands in the constant branch with no tangent.
        RereDiffTensor b = new RereDiffTensor(new double[]{7, 8, 9, 10, 11, 12}, 3, 2);
        assertTrue(b.requiresGrad(), "sanity: default leaf carries requiresGrad");

        UnsupportedOperationException ex = assertThrows(
            UnsupportedOperationException.class, () -> a.mmul(b));
        assertTrue(ex.getMessage().contains("constant-branch operand requires grad"),
            "guard must explain the silent-∂other-drop hazard (M16): " + ex.getMessage());
    }

    /**
     * M16 regression: the SDPA JVP only implements the V-tangent contribution
     * (attention is linear in V). A nonzero Q or K tangent would require the
     * softmax derivative dQ/dK, which is not implemented — returning a wrong
     * (zero) JVP for those terms. The guard must refuse rather than mislead.
     */
    @Test
    void scaledDotProductAttention_nonZeroQTangent_throws() {
        double[] qData = new double[]{1, 0, 0, 1};
        double[] qTang = new double[]{0.5, 0, 0, 0};  // NON-zero Q tangent
        double[] kData = new double[]{1, 0, 0, 1};
        double[] kTang = new double[]{0, 0, 0, 0};
        double[] vData = new double[]{1, 2, 3, 4};
        double[] vTang = new double[]{0.1, 0.2, 0.3, 0.4};
        RereDiffTensor qPrimal = new RereDiffTensor(qData, 1, 2, 2);
        RereDiffTensor kPrimal = new RereDiffTensor(kData, 1, 2, 2);
        RereDiffTensor vPrimal = new RereDiffTensor(vData, 1, 2, 2);
        TangentDiffTensor q = TangentDiffTensor.seed(qPrimal, IFloatTensor.tensor(toF(qTang), 1, 2, 2));
        TangentDiffTensor k = TangentDiffTensor.seed(kPrimal, IFloatTensor.tensor(toF(kTang), 1, 2, 2));
        TangentDiffTensor v = TangentDiffTensor.seed(vPrimal, IFloatTensor.tensor(toF(vTang), 1, 2, 2));

        UnsupportedOperationException ex = assertThrows(
            UnsupportedOperationException.class,
            () -> q.scaledDotProductAttention(k, v, null, 0.0f));
        assertTrue(ex.getMessage().contains("nonzero V tangent"),
            "guard must explain the unimplemented Q/K softmax JVP (M16): " + ex.getMessage());
    }

    /** Symmetric counterpart: a nonzero K tangent must also be refused. */
    @Test
    void scaledDotProductAttention_nonZeroKTangent_throws() {
        double[] qData = new double[]{1, 0, 0, 1};
        double[] qTang = new double[]{0, 0, 0, 0};
        double[] kData = new double[]{1, 0, 0, 1};
        double[] kTang = new double[]{0, 0.3, 0, 0};  // NON-zero K tangent
        double[] vData = new double[]{1, 2, 3, 4};
        double[] vTang = new double[]{0.1, 0.2, 0.3, 0.4};
        TangentDiffTensor q = TangentDiffTensor.seed(new RereDiffTensor(qData, 1, 2, 2), IFloatTensor.tensor(toF(qTang), 1, 2, 2));
        TangentDiffTensor k = TangentDiffTensor.seed(new RereDiffTensor(kData, 1, 2, 2), IFloatTensor.tensor(toF(kTang), 1, 2, 2));
        TangentDiffTensor v = TangentDiffTensor.seed(new RereDiffTensor(vData, 1, 2, 2), IFloatTensor.tensor(toF(vTang), 1, 2, 2));

        assertThrows(UnsupportedOperationException.class,
            () -> q.scaledDotProductAttention(k, v, null, 0.0f));
    }
}