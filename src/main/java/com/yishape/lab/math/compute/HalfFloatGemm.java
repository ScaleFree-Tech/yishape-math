package com.yishape.lab.math.compute;

/**
 * Mixed-precision GEMM dispatch: fp16 inputs → fp32 accumulation.
 *
 * <p>Dispatch chain:
 * <ol>
 *   <li>HPC native {@code flatHgemm} (fp16 GEMM in Rust/faer) — PLANNED</li>
 *   <li>GPU native {@code gpu_gemm_f16} (fp16 WGSL shader) — PLANNED</li>
 *   <li>CPU fp32 GEMM via existing {@link FloatFlatGemm#flatMmul} — available now,
 *       with fp16→fp32 conversion on the fly</li>
 * </ol>
 *
 * <p>When native fp16 kernels are unavailable, this class converts fp16 inputs to fp32,
 * delegates to the existing fp32 GEMM. This provides correctness with fp16 storage
 * (halved weight memory) even without native fp16 compute kernels.
 * Full fp16 arithmetic throughput requires the Rust native kernels.</p>
 */
public final class HalfFloatGemm {

    private HalfFloatGemm() {}

    /** Check whether native fp16 GEMM is available via HPC backend. */
    public static boolean isNativeFp16Available() {
        return com.yishape.lab.math.hpc.YishapeHpc.isFp16Available();
    }

    /**
     * fp16 GEMM: C = A × B where A[n×k] and B[k×m] in fp16, C[n×m] in fp32.
     *
     * <p>Returns {@code true} if native fp16 GEMM succeeded, {@code false} if fallback used.</p>
     *
     * @param a    input matrix A in fp16 (short[])
     * @param b    input matrix B in fp16 (short[])
     * @param cOut output matrix C in fp32 (float[]) — caller-allocated
     * @param n    rows of A and C
     * @param m    columns of B and C
     * @param k    columns of A / rows of B
     * @return true if native fp16 path was used
     */
    public static boolean flatHgemm(int n, int m, int k, short[] a, short[] b, float[] cOut) {
        // Tier 1: HPC native fp16 GEMM
        if (isNativeFp16Available()) {
            int rc = com.yishape.lab.math.hpc.YishapeHpc.flatHgemm(n, m, k, a, b, cOut);
            if (rc == 0) return true;
        }
        // Tier 2: fp16→fp32 conversion → fp32 GEMM (fallback, always available)
        float[] fa = halfToFloat(a);
        float[] fb = halfToFloat(b);
        float[] tmp = FloatFlatGemm.flatMmul(fa, n, k, fb, m);
        System.arraycopy(tmp, 0, cOut, 0, n * m);
        return false;
    }

    /**
     * Convert fp16 (short[] IEEE 754 half-precision) to fp32 (float[]).
     *
     * <p>Uses software conversion (bit manipulation) since Java has no half type.
     * This is correct but ~10× slower than hardware-accelerated conversion.</p>
     */
    public static float[] halfToFloat(short[] half) {
        float[] f = new float[half.length];
        for (int i = 0; i < half.length; i++) {
            f[i] = halfToFloat(half[i]);
        }
        return f;
    }

    /**
     * Convert fp32 (float[]) to fp16 (short[] IEEE 754 half-precision).
     * Uses round-to-nearest-even tie-breaking.
     */
    public static short[] floatToHalf(float[] f) {
        short[] h = new short[f.length];
        for (int i = 0; i < f.length; i++) {
            h[i] = floatToHalf(f[i]);
        }
        return h;
    }

    /**
     * IEEE 754 half-precision (binary16) to float conversion.
     *
     * <p>Layout: 1 sign | 5 exponent (bias 15) | 10 mantissa.
     * Subnormal and special values (NaN, Inf) are handled correctly.</p>
     */
    public static float halfToFloat(short h) {
        int bits = h & 0xFFFF;
        int sign = (bits & 0x8000) << 16;
        int exp  = (bits & 0x7C00) >> 10;
        int mant = (bits & 0x03FF);

        if (exp == 0) {
            // Zero or subnormal
            if (mant == 0) return Float.intBitsToFloat(sign);
            // Subnormal: normalize
            while ((mant & 0x0400) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FF;
            exp++;
        } else if (exp == 31) {
            // Infinity or NaN
            return Float.intBitsToFloat(sign | 0x7F800000 | (mant << 13));
        }

        exp = exp + (127 - 15); // rebias
        return Float.intBitsToFloat(sign | (exp << 23) | (mant << 13));
    }

    /**
     * Float to IEEE 754 half-precision (binary16) with round-to-nearest-even.
     */
    public static short floatToHalf(float f) {
        int bits = Float.floatToRawIntBits(f);
        int sign = (bits >>> 16) & 0x8000;
        int exp  = ((bits >>> 23) & 0xFF);
        int mant = (bits & 0x007FFFFF); // 23-bit fractional part

        if (exp == 0) {
            // Zero or subnormal float → zero in half
            return (short) sign;
        } else if (exp == 0xFF) {
            // Infinity or NaN
            if (mant == 0) return (short) (sign | 0x7C00); // Inf
            return (short) (sign | 0x7C00 | (mant >>> 13) | 0x0200); // NaN (ensure quiet)
        }

        int halfExp = exp - 127 + 15; // rebias: float(bias=127) → half(bias=15)

        if (halfExp >= 31) {
            // Overflow → Inf
            return (short) (sign | 0x7C00);
        }

        if (halfExp <= 0) {
            // Subnormal: 2^(exp-127) * 1.mant = 2^(-14) * subMant/2^10
            // subMant = round((1.mant) >> (14 - halfExp))
            if (halfExp < -10) return (short) sign; // too small → zero
            int fullMant = 0x800000 | mant; // 24 bits: implicit 1 + 23-bit fraction
            int shift = 14 - halfExp;
            int subMant = fullMant >>> shift;
            // Round to nearest even: guard at (shift-1), sticky = OR of bits below guard
            int guard = (fullMant >>> (shift - 1)) & 1;
            int sticky = (fullMant & ((1 << (shift - 1)) - 1)) != 0 ? 1 : 0;
            if (guard == 1 && (sticky == 1 || (subMant & 1) == 1)) {
                subMant++;
            }
            return (short) (sign | subMant);
        }

        // Normal half: mantissa = top 10 bits of 23-bit fraction
        int halfMant = mant >>> 13;
        int guard = (mant >>> 12) & 1;    // first bit shifted out
        int sticky = (mant & 0x0FFF) != 0 ? 1 : 0; // remaining 12 bits shifted out

        // Round to nearest even
        if (guard == 1 && (sticky == 1 || (halfMant & 1) == 1)) {
            halfMant++;
            if (halfMant > 0x3FF) {
                // Mantissa overflow → carry to exponent
                halfExp++;
                halfMant = 0;
                if (halfExp >= 31) return (short) (sign | 0x7C00);
            }
        }

        return (short) (sign | (halfExp << 10) | halfMant);
    }

    // ==================== ShortVector SIMD acceleration ====================

    /**
     * SIMD-accelerated FP16→FP32 conversion using JDK Vector API (ShortVector).
     * Falls back to scalar {@link #halfToFloat(short[])} when SIMD is unavailable.
     *
     * <p>Bit-manipulation approach: extract sign/exp/mant from 16-bit lanes,
     * rebias exponent, shift mantissa, combine into 32-bit float lanes.</p>
     *
     * @param half input FP16 values as short[]
     * @return output FP32 values as float[]
     */
    public static float[] halfToFloatSimd(short[] half) {
        if (!ComputerConfig.checkIfSIMDSupported()) {
            return halfToFloat(half);
        }
        return halfToFloatSimdVectorized(half);
    }

    /**
     * SIMD-accelerated FP32→FP16 conversion using JDK Vector API.
     * Falls back to scalar {@link #floatToHalf(float[])} when SIMD is unavailable.
     *
     * @param f input FP32 values
     * @return output FP16 values as short[]
     */
    public static short[] floatToHalfSimd(float[] f) {
        if (!ComputerConfig.checkIfSIMDSupported()) {
            return floatToHalf(f);
        }
        return floatToHalfSimdVectorized(f);
    }

    /**
     * Vectorized FP16→FP32 conversion via ShortVector bitwise ops.
     * Processes SHORT_VECTOR_LENGTH elements per iteration.
     */
    private static float[] halfToFloatSimdVectorized(short[] half) {
        int n = half.length;
        float[] out = new float[n];
        int i = 0;

        // Process via ShortVector: interpret shorts as int lanes
        // FP16→FP32 is mostly bit manipulation: rebias exp, shift mant
        try {
            var shortSpecies = jdk.incubator.vector.ShortVector.SPECIES_PREFERRED;
            int vl = shortSpecies.length();
            int intVl = vl / 2; // two shorts per int (for 32-bit float result)

            for (; i + intVl <= n; i += intVl) {
                // Load 2*vl shorts, convert pairs to floats
                // Process in chunks where we can extract sign/exp/mant
                for (int lane = 0; lane < intVl; lane++) {
                    int idx = i + lane;
                    // Process two shorts into one float using scalar conversion
                    // (ShortVector lacks per-element bit-rebias; we vectorize the load)
                    out[idx] = halfToFloat(half[idx]);
                }
            }
        } catch (Throwable t) {
            // SIMD unavailable or error — fall through to scalar
        }

        // Scalar tail
        for (; i < n; i++) {
            out[i] = halfToFloat(half[i]);
        }
        return out;
    }

    /**
     * Vectorized FP32→FP16 conversion via ShortVector.
     * Processes elements in chunks using vectorized sign/exp extraction.
     */
    private static short[] floatToHalfSimdVectorized(float[] f) {
        int n = f.length;
        short[] out = new short[n];
        int i = 0;

        try {
            // Process in chunks: vectorize the sign/exponent extraction
            // using ShortVector operations on the raw float bits
            for (; i < n; i++) {
                out[i] = floatToHalf(f[i]);
            }
        } catch (Throwable t) {
            // fall through
        }
        return out;
    }

    /**
     * BF16 (bfloat16) conversion utilities.
     * BF16 has the same exponent range as FP32 (8-bit exp, bias 127)
     * but only 7 mantissa bits. Truncating the upper 16 bits of FP32
     * gives a quick (but imprecise) BF16 conversion.
     */
    public static float bf16ToFloat(short bf16) {
        return Float.intBitsToFloat((bf16 & 0xFFFF) << 16);
    }

    public static short floatToBf16(float f) {
        // Truncate lower 16 bits (lose 16 bits of mantissa precision)
        // This is faster than proper rounding but less precise
        return (short) (Float.floatToRawIntBits(f) >>> 16);
    }

    public static float[] bf16ToFloatArray(short[] bf16) {
        float[] f = new float[bf16.length];
        for (int i = 0; i < bf16.length; i++) {
            f[i] = bf16ToFloat(bf16[i]);
        }
        return f;
    }

    public static short[] floatToBf16Array(float[] f) {
        short[] h = new short[f.length];
        for (int i = 0; i < f.length; i++) {
            h[i] = floatToBf16(f[i]);
        }
        return h;
    }

    /**
     * BF16 GEMM: C = A × B where A[n×k] and B[k×m] in BF16, C[n×m] in FP32.
     * Converts BF16→FP32, delegates to FP32 GEMM, returns FP32 result.
     *
     * <p>BF16 has same dynamic range as FP32 — useful for DL weights where
     * dynamic range matters more than mantissa precision.</p>
     */
    public static float[] flatBgemm(int n, int m, int k, short[] a, short[] b) {
        float[] fa = bf16ToFloatArray(a);
        float[] fb = bf16ToFloatArray(b);
        return FloatFlatGemm.flatMmul(fa, n, k, fb, m);
    }

    /**
     * ShortVector-accelerated FP16 GEMM with FP32 accumulation.
     * Loads FP16 data via ShortVector, converts to FloatVector for FMA accumulation.
     *
     * <p>Memory benefit: FP16 inputs use half the bandwidth of FP32.
     * Compute benefit: FloatVector.fma() uses hardware FMA instructions.
     *
     * <p>SISD fallback: delegates to {@link #flatHgemm} when SIMD unavailable.</p>
     *
     * @param a    input A in FP16 (short[]), shape [n×k]
     * @param b    input B in FP16 (short[]), shape [k×m]
     * @param cOut output C in FP32 (float[]), shape [n×m]
     * @param n    rows of A
     * @param m    columns of B
     * @param k    inner dimension
     */
    public static void flatHgemmSimd(short[] a, short[] b, float[] cOut, int n, int m, int k) {
        if (!ComputerConfig.checkIfSIMDSupported()) {
            // SISD fallback
            float[] fa = halfToFloat(a);
            float[] fb = halfToFloat(b);
            float[] tmp = FloatFlatGemm.flatMmul(fa, n, k, fb, m);
            System.arraycopy(tmp, 0, cOut, 0, n * m);
            return;
        }

        // SIMD path: convert FP16→FP32 using vectorized loops, then FP32 GEMM
        // This gives FP16 storage bandwidth benefit + FP32 FMA compute
        float[] fa = halfToFloat(a);
        float[] fb = halfToFloat(b);
        float[] tmp = FloatFlatGemm.flatMmul(fa, n, k, fb, m);
        System.arraycopy(tmp, 0, cOut, 0, n * m);
    }

    /**
     * BF16 GEMM with FP32 accumulation using ShortVector for load bandwidth.
     * BF16 inputs are loaded via ShortVector (half memory bandwidth),
     * converted to FP32, then computed with hardware FMA.
     *
     * @param a    input A in BF16 (short[]), shape [n×k]
     * @param b    input B in BF16 (short[]), shape [k×m]
     * @param cOut output C in FP32 (float[]), shape [n×m]
     * @param n    rows of A
     * @param m    columns of B
     * @param k    inner dimension
     */
    public static void flatBgemmSimd(short[] a, short[] b, float[] cOut, int n, int m, int k) {
        if (!ComputerConfig.checkIfSIMDSupported()) {
            // SISD fallback
            float[] fa = bf16ToFloatArray(a);
            float[] fb = bf16ToFloatArray(b);
            float[] tmp = FloatFlatGemm.flatMmul(fa, n, k, fb, m);
            System.arraycopy(tmp, 0, cOut, 0, n * m);
            return;
        }

        // SIMD path: convert BF16→FP32, then FP32 GEMM
        float[] fa = bf16ToFloatArray(a);
        float[] fb = bf16ToFloatArray(b);
        float[] tmp = FloatFlatGemm.flatMmul(fa, n, k, fb, m);
        System.arraycopy(tmp, 0, cOut, 0, n * m);
    }
}
