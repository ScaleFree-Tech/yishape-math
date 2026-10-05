package com.yishape.lab.math.compute;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Flat f32 GEMM suite: every public dispatch entry against a naive reference.
 *
 * <p>Covers the dispatch chain GPU → HPC sgemm → HPC f64 bridge → SIMD →
 * scalar as a whole (whichever backends this machine has), plus the
 * invariants that bit each past bug: deterministic repeat results, offset
 * slicing, ASSIGNMENT semantics into dirty output buffers (the
 * overwrite-vs-accumulate family), all four transpose modes, and batched
 * layout.</p>
 */
public class FloatFlatGemmTest {

    /** Naive reference in f64 accumulation. */
    private static float[] refMmul(float[] a, int m, int k, float[] b, int n, boolean ta, boolean tb) {
        float[] c = new float[m * n];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double s = 0;
                for (int kk = 0; kk < k; kk++) {
                    float av = ta ? a[kk * m + i] : a[i * k + kk];
                    float bv = tb ? b[j * k + kk] : b[kk * n + j];
                    s += (double) av * bv;
                }
                c[i * n + j] = (float) s;
            }
        }
        return c;
    }

    private static float[] pattern(int len, int seed) {
        float[] d = new float[len];
        for (int i = 0; i < len; i++) {
            d[i] = ((i * 31 + seed * 7) % 23) / 23.0f - 0.5f;
        }
        return d;
    }

    private static void assertClose(float[] expected, float[] actual, float tol, String what) {
        assertEquals(expected.length, actual.length, what + ": length");
        double max = 0;
        for (int i = 0; i < expected.length; i++) {
            max = Math.max(max, Math.abs(expected[i] - actual[i]));
        }
        assertTrue(max <= tol, what + ": maxDiff=" + max + " > " + tol);
    }

    @Test
    public void mainEntryMatchesReference() {
        int[][] shapes = {{1, 1, 1}, {3, 5, 7}, {4, 4, 4}, {33, 17, 25}, {16, 384, 384}};
        for (int[] s : shapes) {
            int m = s[0], k = s[1], n = s[2];
            float[] a = pattern(m * k, 1);
            float[] b = pattern(k * n, 2);
            float[] expected = refMmul(a, m, k, b, n, false, false);
            float[] actual = FloatFlatGemm.flatMmul(a, m, k, b, n);
            assertClose(expected, actual, 1e-3f, "flatMmul " + m + "x" + k + "x" + n);
        }
    }

    @Test
    public void repeatedCallsAreBitIdentical() {
        int m = 16, k = 384, n = 384;
        float[] a = pattern(m * k, 3);
        float[] b = pattern(k * n, 4);
        float[] first = FloatFlatGemm.flatMmul(a, m, k, b, n);
        for (int run = 0; run < 4; run++) {
            float[] next = FloatFlatGemm.flatMmul(a, m, k, b, n);
            assertArrayEquals(first, next, "flatMmul run " + run + " differs from run 0");
        }
    }

    @Test
    public void offsetOverloadMatchesReference() {
        int m = 9, k = 11, n = 13;
        float[] a = pattern(m * k + 5, 5);
        float[] b = pattern(k * n + 7, 6);
        float[] aSlice = java.util.Arrays.copyOfRange(a, 3, 3 + m * k);
        float[] bSlice = java.util.Arrays.copyOfRange(b, 2, 2 + k * n);
        float[] expected = refMmul(aSlice, m, k, bSlice, n, false, false);
        float[] actual = FloatFlatGemm.flatMmul(a, 3, m, k, b, 2, n);
        assertClose(expected, actual, 1e-3f, "offset flatMmul");
    }

    /**
     * ASSIGNMENT semantics: the caller-owned output buffer arrives DIRTY
     * (pooled buffers are never clean) — every dispatch path must overwrite
     * it completely. The scalar fallback accumulates with +=, so a partial
     * write by a failed HPC attempt plus a dirty buffer would double-count
     * (this exact omission was fixed in the offset overload 2026-10-05).
     */
    @Test
    public void outputBufferVariantOverwritesDirtyBuffer() {
        int m = 16, k = 32, n = 24;
        float[] a = pattern(m * k, 7);
        float[] b = pattern(k * n, 8);
        float[] expected = refMmul(a, m, k, b, n, false, false);

        float[] dirty = new float[m * n + 4];
        java.util.Arrays.fill(dirty, 0.25f);
        FloatFlatGemm.flatMmul(a, m, k, b, n, dirty, 0);
        for (int i = 0; i < m * n; i++) {
            assertEquals(expected[i], dirty[i], 1e-3f, "output buffer must be overwritten at " + i);
        }
        // elements past m*n untouched
        assertEquals(0.25f, dirty[m * n], 0f, "must not write past the output range");
    }

    @Test
    public void outputBufferVariantHonorsOffset() {
        int m = 5, k = 6, n = 7;
        float[] a = pattern(m * k, 9);
        float[] b = pattern(k * n, 10);
        float[] expected = refMmul(a, m, k, b, n, false, false);
        float[] out = new float[3 + m * n];
        java.util.Arrays.fill(out, -1f);
        FloatFlatGemm.flatMmul(a, m, k, b, n, out, 3);
        for (int i = 0; i < m * n; i++) {
            assertEquals(expected[i], out[3 + i], 1e-3f, "cOff output at " + i);
        }
        assertEquals(-1f, out[0], 0f, "prefix must be untouched");
    }

    @Test
    public void transposeModesMatchReference() {
        // transp: 0=NN, 1=TN (A transposed), 2=NT (B transposed), 3=TT
        int m = 12, k = 9, n = 14;
        float[] a = pattern(m * k, 11);      // stored [m,k] for NN; [k,m] when ta
        float[] b = pattern(k * n, 12);
        float[] aT = refTranspose(a, m, k);
        float[] bT = refTranspose(b, k, n);
        for (int transp = 0; transp < 4; transp++) {
            boolean ta = (transp & 1) != 0;
            boolean tb = (transp & 2) != 0;
            // physical storage for A is [k,m] when it must be transposed
            float[] aPhys = ta ? aT : a;
            float[] bPhys = tb ? bT : b;
            float[] expected = refMmul(ta ? aPhys : a, m, k, tb ? bPhys : b, n, ta, tb);
            float[] actual = FloatFlatGemm.flatMmulTransp(aPhys, m, k, bPhys, n, transp);
            assertClose(expected, actual, 1e-3f, "flatMmulTransp transp=" + transp);
        }
    }

    private static float[] refTranspose(float[] x, int rows, int cols) {
        float[] t = new float[rows * cols];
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
        float[] a = pattern(batch * m * k, 13);
        float[] b = pattern(batch * k * n, 14);
        float[] actual = FloatFlatGemm.flatMmulBatched(a, b, batch, m, k, n);
        assertEquals(batch * m * n, actual.length);
        for (int bi = 0; bi < batch; bi++) {
            float[] aB = java.util.Arrays.copyOfRange(a, bi * m * k, (bi + 1) * m * k);
            float[] bB = java.util.Arrays.copyOfRange(b, bi * k * n, (bi + 1) * k * n);
            float[] expected = refMmul(aB, m, k, bB, n, false, false);
            for (int i = 0; i < m * n; i++) {
                assertEquals(expected[i], actual[bi * m * n + i], 1e-3f,
                        "batch " + bi + " element " + i);
            }
        }
    }
}
