package com.yishape.lab.math.compute;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Flat f64 GEMM suite: dispatch entry points against a naive reference,
 * deterministic repeats, transpose modes, and batched layout.
 */
public class DoubleFlatGemmTest {

    private static double[] refMmul(double[] a, int m, int k, double[] b, int n, boolean ta, boolean tb) {
        double[] c = new double[m * n];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double s = 0;
                for (int kk = 0; kk < k; kk++) {
                    double av = ta ? a[kk * m + i] : a[i * k + kk];
                    double bv = tb ? b[j * k + kk] : b[kk * n + j];
                    s += av * bv;
                }
                c[i * n + j] = s;
            }
        }
        return c;
    }

    private static double[] pattern(int len, int seed) {
        double[] d = new double[len];
        for (int i = 0; i < len; i++) {
            d[i] = ((i * 31 + seed * 7) % 23) / 23.0 - 0.5;
        }
        return d;
    }

    private static void assertClose(double[] expected, double[] actual, double tol, String what) {
        assertEquals(expected.length, actual.length, what + ": length");
        double max = 0;
        for (int i = 0; i < expected.length; i++) {
            max = Math.max(max, Math.abs(expected[i] - actual[i]));
        }
        assertTrue(max <= tol, what + ": maxDiff=" + max + " > " + tol);
    }

    @Test
    public void mainEntryMatchesReference() {
        int[][] shapes = {{1, 1, 1}, {3, 5, 7}, {8, 8, 8}, {17, 33, 25}, {64, 128, 64}};
        for (int[] s : shapes) {
            int m = s[0], k = s[1], n = s[2];
            double[] a = pattern(m * k, 1);
            double[] b = pattern(k * n, 2);
            double[] expected = refMmul(a, m, k, b, n, false, false);
            double[] actual = DoubleFlatGemm.flatMmul(a, m, k, b, n);
            assertClose(expected, actual, 1e-9, "double flatMmul " + m + "x" + k + "x" + n);
        }
    }

    @Test
    public void repeatedCallsAreBitIdentical() {
        int m = 64, k = 128, n = 64;
        double[] a = pattern(m * k, 3);
        double[] b = pattern(k * n, 4);
        double[] first = DoubleFlatGemm.flatMmul(a, m, k, b, n);
        for (int run = 0; run < 3; run++) {
            assertArrayEquals(first, DoubleFlatGemm.flatMmul(a, m, k, b, n),
                    "double flatMmul run " + run + " differs from run 0");
        }
    }

    @Test
    public void transposeModesMatchReference() {
        int m = 9, k = 11, n = 7;
        double[] a = pattern(m * k, 5);
        double[] b = pattern(k * n, 6);
        double[] aT = refTranspose(a, m, k);
        double[] bT = refTranspose(b, k, n);
        for (int transp = 0; transp < 4; transp++) {
            boolean ta = (transp & 1) != 0;
            boolean tb = (transp & 2) != 0;
            double[] aPhys = ta ? aT : a;
            double[] bPhys = tb ? bT : b;
            double[] expected = refMmul(aPhys, m, k, bPhys, n, ta, tb);
            double[] actual = DoubleFlatGemm.flatMmulTransp(aPhys, m, k, bPhys, n, transp);
            assertClose(expected, actual, 1e-9, "double flatMmulTransp transp=" + transp);
        }
    }

    private static double[] refTranspose(double[] x, int rows, int cols) {
        double[] t = new double[rows * cols];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                t[j * rows + i] = x[i * cols + j];
            }
        }
        return t;
    }

    @Test
    public void batchedMatchesPerBatchReference() {
        int batch = 3, m = 8, k = 10, n = 6;
        double[] a = pattern(batch * m * k, 7);
        double[] b = pattern(batch * k * n, 8);
        double[] actual = DoubleFlatGemm.flatMmulBatched(a, b, batch, m, k, n);
        assertEquals(batch * m * n, actual.length);
        for (int bi = 0; bi < batch; bi++) {
            double[] aB = java.util.Arrays.copyOfRange(a, bi * m * k, (bi + 1) * m * k);
            double[] bB = java.util.Arrays.copyOfRange(b, bi * k * n, (bi + 1) * k * n);
            double[] expected = refMmul(aB, m, k, bB, n, false, false);
            for (int i = 0; i < m * n; i++) {
                assertEquals(expected[i], actual[bi * m * n + i], 1e-9,
                        "double batch " + bi + " element " + i);
            }
        }
    }
}
