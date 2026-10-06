package com.yishape.lab.math.autodiff.graph;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Canonical input/output index schema for every {@code graphOpTag} used in
 * cross-backend graph execution (Java → JSON → HPC/GPU).
 *
 * <h2>⚠️⚠️⚠️  CRITICAL: SINGLE SOURCE OF TRUTH  ⚠️⚠️⚠️</h2>
 *
 * <p>This class is the <b>single source of truth</b> in code form. The
 * {@code yishape-dl/private_docs/CUSTOM_OP_CONTRACT.md} document provides the
 * human-readable version.</p>
 *
 * <p><b style="color:red">CHANGING ANY CONSTANT IN THIS FILE WITHOUT UPDATING
 * ALL 3 MIRROR LOCATIONS WILL CAUSE SILENT INCORRECT RESULTS.</b>
 * The graph executors in HPC (Rust/faer) and GPU (Rust/wgpu) read inputs
 * <b>by array index</b> — an index mismatch produces garbage output with
 * zero error messages. This is the #1 cause of "loss looks normal but
 * accuracy is random" bugs.</p>
 *
 * <h3>Mandatory change checklist</h3>
 * <p>Changes to any op's input ordering, scalar bit layout, or backward grad
 * order <b>MUST</b> update ALL of:</p>
 * <ol>
 *   <li><b>This class</b> (yishape-math) — you are here</li>
 *   <li><b>{@code yishape_math_rust/src/op_schema.rs}</b> — HPC faer backend</li>
 *   <li><b>{@code yishape_math_gpu/src/ops/op_schema.rs}</b> — GPU wgpu backend</li>
 *   <li><b>{@code yishape-dl/private_docs/CUSTOM_OP_CONTRACT.md}</b> — human-readable spec</li>
 *   <li><b>All yishape-dl CustomOp forward/backward methods</b> that use the changed op</li>
 * </ol>
 *
 * <h3>What happens if you don't sync</h3>
 * <ul>
 *   <li>Java CustomOp reads input[2] as bias, but HPC graph executor reads input[2] as weight — bias values become weight values</li>
 *   <li>Backward returns grads in wrong order — wrong parameter gets updated</li>
 *   <li>No exception, no error message, loss decreases normally, model never converges</li>
 * </ul>
 *
 * <h3>Usage</h3>
 * <pre>{@code
 * // In yishape-dl CustomOp:
 * op.tensorApply(shape,
 *     input,                    // GraphOpSchema.MHA.X
 *     wQkvT,                    // GraphOpSchema.MHA.W_QKV
 *     qkvBias.asLeafTensor(),   // GraphOpSchema.MHA.QKV_BIAS
 *     wOutT,                    // GraphOpSchema.MHA.woIdx(hasBias)
 *     outBias.asLeafTensor()    // GraphOpSchema.MHA.OUT_BIAS (when hasBias)
 * );
 * }</pre>
 *
 * <h3>Conditional inputs</h3>
 * Some ops have optional inputs (e.g. bias). When the optional input is absent,
 * subsequent indices shift. Always use the helper methods
 * ({@code woIdx(hasBias)}, etc.) rather than hardcoded numbers.
 *
 * @see <a href="file:../../../yishape-dl/private_docs/CUSTOM_OP_CONTRACT.md">CUSTOM_OP_CONTRACT.md</a>
 */
public final class GraphOpSchema {

    private GraphOpSchema() { /* constants only */ }

    // ========================================================================
    // 1. Multi-Head Attention
    // ========================================================================

    /**
     * Multi-Head Self/Cross Attention with combined QKV projection.
     *
     * @implNote This is the most complex op in terms of conditional input
     *           indexing. When hasBias=false, inputs.length=3 and WO shifts from
     *           index 3 to index 2. Both Java CustomOp.forward() and Rust
     *           graph executors must handle this shift identically.
     *           Use {@link #woIdx(boolean)} rather than hardcoded indices.
     */
    public static final class MHA {
        public static final String TAG = "mha";

        // --- Forward inputs (no bias: len=3, with bias: len=5) ---
        /** Input sequence x, shape [seqLen * dModel] */
        public static final int X = 0;
        /** Combined QKV weight, shape [qkvWidth * dModel] */
        public static final int W_QKV = 1;
        /** QKV bias, shape [qkvWidth] (only when hasBias=true) */
        public static final int QKV_BIAS = 2;
        /** Output projection weight index when bias IS present */
        public static final int WO_WITH_BIAS = 3;
        /** Output projection weight index when bias is NOT present */
        public static final int WO_NO_BIAS = 2;
        /** Output bias, shape [dModel] (only when hasBias=true) */
        public static final int OUT_BIAS = 4;

        /** Output projection weight index given hasBias flag. */
        public static int woIdx(boolean hasBias) { return hasBias ? WO_WITH_BIAS : WO_NO_BIAS; }

        // --- Scalar bit packing ---
        /** scalarParam bit ranges: [63-48 reserved] [47-32 numHeads] [31-16 numKVHeads] [15-0 dModel]
         *  Raw values (no v-1 encoding — 16-bit fields cover 0..65535).
         *  All values fit in f64 53-bit mantissa. */
        public static final int SCALAR_NUMHEADS_SHIFT = 32;
        public static final long SCALAR_NUMHEADS_MASK = 0xFFFFL;
        public static final int SCALAR_NUMKVHEADS_SHIFT = 16;
        public static final long SCALAR_NUMKVHEADS_MASK = 0xFFFFL;
        public static final int SCALAR_DMODEL_SHIFT = 0;
        public static final long SCALAR_DMODEL_MASK = 0xFFFFL;

        /** scalarParam2 bit ranges: [63-48 reserved] [47-32 seqLen] [31-2 reserved] [1 causal] [0 hasBias]
         *  Raw seqLen (no v-1 encoding — 16-bit field covers 0..65535). */
        public static final int SCALAR2_SEQLEN_SHIFT = 32;
        public static final long SCALAR2_SEQLEN_MASK = 0xFFFFL;
        public static final int SCALAR2_CAUSAL_BIT = 1;
        public static final int SCALAR2_HASBIAS_BIT = 0;

        // --- Backward grad return indices ---
        /** d_x gradient (always returned) */
        public static final int GRAD_DX = 0;
        /** d_wQkv gradient (always returned) */
        public static final int GRAD_DWQKV = 1;
        /** d_qkvBias gradient (only when hasBias) */
        public static final int GRAD_DQKVBIAS = 2;
        /** d_wo gradient (always returned) */
        public static final int GRAD_DWO = 3;
        /** d_outBias gradient (only when hasBias) */
        public static final int GRAD_DOUTBIAS = 4;
        /** Backward gradient count without bias */
        public static final int GRAD_LEN_NO_BIAS = 3;  // DX, DWQKV, DWO
        /** Backward gradient count with bias */
        public static final int GRAD_LEN_WITH_BIAS = 5; // + DQKVBIAS, DOUTBIAS
    }

    // ========================================================================
    // 1b. Scaled Dot-Product Attention (separate Q/K/V, multi-head)
    // ========================================================================

    /**
     * Scaled Dot-Product Attention with <b>separate</b> Q/K/V inputs (cross-attention
     * friendly: Q derives from the target, K/V from the memory; {@code seqQ} may differ
     * from {@code seqK}). Unlike {@link MHA} (combined QKV projection), this op performs
     * <b>attention only</b> — projections are separate AD nodes in the caller.
     *
     * <p>The op accepts {@code numHeads} (packed in {@code scalarParam2}) and splits each
     * of Q/K/V (shape {@code [batch * seq * dModel]}, head-interleaved layout) into
     * {@code numHeads} heads of {@code headDim = dModel / numHeads} internally, so the
     * caller never emits AD head-split nodes. {@code numHeads == 0} ⇒ single-head
     * backward-compat (the original behaviour: dk = dv = dModel, no head split).
     *
     * <p>Output shape is read by the graph executor from {@code node.shape}:
     * {@code [batch, seqQ, dModel]} (3D) or {@code [seqQ, dModel]} (2D ⇒ batch=1).
     *
     * @implNote Input indices are fixed (no conditional shift). The graph executors read
     *           {@code numHeads} from the low 16 bits of {@code scalarParam2}; a mismatch
     *           across the 3 mirrors causes silent wrong results (single-head fallback).
     */
    public static final class SDPA {
        public static final String TAG = "scaledDotProductAttention";

        // --- Forward inputs (always len=3) ---
        /** Query, shape [batch * seqQ * dModel] (head-interleaved) */
        public static final int Q = 0;
        /** Key, shape [batch * seqK * dModel] (head-interleaved) */
        public static final int K = 1;
        /** Value, shape [batch * seqK * dModel] (head-interleaved) */
        public static final int V = 2;

        // --- Scalar bit packing ---
        /** scalarParam: dropout rate as a raw f64 (full 64 bits). DL passes 0.0. */
        public static final int SCALAR_DROPOUT_SHIFT = 0;
        public static final long SCALAR_DROPOUT_MASK = 0xFFFFFFFFFFFFFFFFL;

        /** scalarParam2 bit ranges: [63-16 reserved] [15-0 numHeads].
         *  Raw numHeads (no v-1 encoding — 16-bit field covers 0..65535). 0 ⇒ single-head. */
        public static final int SCALAR2_NUMHEADS_SHIFT = 0;
        public static final long SCALAR2_NUMHEADS_MASK = 0xFFFFL;

        /** Pack numHeads into the scalarParam2 f64 value (low 16 bits). */
        public static double packNumHeads(int numHeads) {
            long bits = ((long) numHeads) & SCALAR2_NUMHEADS_MASK;
            return Double.longBitsToDouble(bits);
        }

        // --- Backward grad return indices (always 3, in Q/K/V order) ---
        /** d_q gradient (always returned) */
        public static final int GRAD_DQ = 0;
        /** d_k gradient (always returned) */
        public static final int GRAD_DK = 1;
        /** d_v gradient (always returned) */
        public static final int GRAD_DV = 2;
    }

    // ========================================================================
    // 2. Fully Connected (Linear)
    //
    // ## WEIGHT FORMAT CONTRACT — READ BEFORE MODIFYING ##
    //
    // WEIGHT is stored as [outFeatures × inFeatures] ROW-MAJOR.
    // This is the TRAINING format (Java Linear layer), NOT the ONNX format.
    //
    // GPU:   weight [outF, inF] row-major → linear shader needs TRANSP_B (2)
    //        so B is read as logical [inF, outF] for GEMM C = A @ B^T.
    // HPC:   faer column-major — row-major [outF, inF] is equivalent to
    //        col-major [inF, outF] (same flat memory). Uses from_column_major_slice.
    //
    // The ONNX MatMul op uses "matmul" tag with standard [inF, outF] format.
    // DO NOT confuse "linear" (training) with "matmul" (ONNX).
    //
    // ⛔ Square weights ([768,768]) silently hide transp bugs.
    //    Only rectangular weights ([768,3072]) expose mismatches.
    // ⛔ When changing WEIGHT format, update ALL 4 locations:
    //    1. This file (Java)
    //    2. yishape_math_rust/src/op_schema.rs
    //    3. yishape_math_gpu/src/ops/op_schema.rs
    //    4. CUSTOM_OP_CONTRACT.md §Linear
    // ========================================================================

    public static final class Linear {
        public static final String TAG = "linear";

        /** Input x, shape [batch * inFeatures] */
        public static final int X = 0;
        /**
         * Weight matrix, shape [outFeatures × inFeatures] ROW-MAJOR.
         * ⛔ TRAINING FORMAT — NOT the ONNX [inF, outF] format.
         * See class-level javadoc for cross-backend contract details.
         */
        public static final int WEIGHT = 1;
        /** Bias vector, shape [outFeatures] (only when hasBias, index=2) */
        public static final int BIAS = 2;

        /** Total inputs without bias */
        public static final int LEN_NO_BIAS = 2;
        /** Total inputs with bias */
        public static final int LEN_WITH_BIAS = 3;

        // Scalar packing: [63-48 reserved] [47-32 batchSize] [31-16 outFeatures] [15-0 inFeatures]
        public static final int SCALAR_BATCH_SHIFT = 32;
        public static final long SCALAR_BATCH_MASK = 0xFFFFL;
        public static final int SCALAR_OUT_SHIFT = 16;
        public static final long SCALAR_OUT_MASK = 0xFFFFL;
        public static final int SCALAR_IN_SHIFT = 0;
        public static final long SCALAR_IN_MASK = 0xFFFFL;

        // Backward
        public static final int GRAD_DX = 0;
        public static final int GRAD_DWEIGHT = 1;
        public static final int GRAD_DBIAS = 2; // conditional
        /** Backward gradient count without bias */
        public static final int GRAD_LEN_NO_BIAS = 2;
        /** Backward gradient count with bias */
        public static final int GRAD_LEN_WITH_BIAS = 3;
    }

    // ========================================================================
    // 3. 2D Convolution
    // ========================================================================

    public static final class Conv2d {
        public static final String TAG = "conv2d";

        public static final int X = 0;
        public static final int WEIGHT = 1; // [outCh * kH * kW * C]
        public static final int BIAS = 2;   // conditional

        public static final int LEN_NO_BIAS = 2;
        public static final int LEN_WITH_BIAS = 3;

        // Backward
        public static final int GRAD_DX = 0;
        public static final int GRAD_DWEIGHT = 1;
        public static final int GRAD_DBIAS = 2; // conditional
        /** Backward gradient count without bias */
        public static final int GRAD_LEN_NO_BIAS = 2;
        /** Backward gradient count with bias */
        public static final int GRAD_LEN_WITH_BIAS = 3;
    }

    // ========================================================================
    // 3b. 2D Transposed Convolution
    // ========================================================================

    public static final class ConvTranspose2d {
        public static final String TAG = "convTranspose2d";

        public static final int X = 0;      // [H * W * inCh]
        public static final int WEIGHT = 1; // [outCh * inCh * kH * kW]
        public static final int BIAS = 2;   // conditional, [outCh]

        public static final int LEN_NO_BIAS = 2;
        public static final int LEN_WITH_BIAS = 3;

        // Backward
        public static final int GRAD_DX = 0;
        public static final int GRAD_DWEIGHT = 1;
        public static final int GRAD_DBIAS = 2; // conditional
        /** Backward gradient count without bias */
        public static final int GRAD_LEN_NO_BIAS = 2;
        /** Backward gradient count with bias */
        public static final int GRAD_LEN_WITH_BIAS = 3;
    }

    // ========================================================================
    // 4. Batch Normalization 2D (training mode)
    // ========================================================================

    public static final class BatchNorm2d {
        public static final String TAG = "batchNorm2d";

        public static final int X = 0;     // [N * H * W * C]
        public static final int GAMMA = 1; // [C]
        public static final int BETA = 2;  // [C]
        public static final int LEN = 3;

        // Scalar: [63-48 reserved] [47-32 N] [31-16 C] [15-0 H*W]
        public static final int SCALAR_N_SHIFT = 32;
        public static final long SCALAR_N_MASK = 0xFFFFL;
        public static final int SCALAR_C_SHIFT = 16;
        public static final long SCALAR_C_MASK = 0xFFFFL;
        public static final int SCALAR_HW_SHIFT = 0;
        public static final long SCALAR_HW_MASK = 0xFFFFL;

        // Backward
        public static final int GRAD_DX = 0;
        public static final int GRAD_DGAMMA = 1;
        public static final int GRAD_DBETA = 2;
    }

    // ========================================================================
    // 5. Layer Normalization
    // ========================================================================

    public static final class LayerNorm {
        public static final String TAG = "layerNorm";

        public static final int X = 0;     // [batch * features]
        public static final int GAMMA = 1; // [features]
        public static final int BETA = 2;  // [features]
        public static final int LEN = 3;

        // Scalar: [63-48 reserved] [47-32 batchSize] [31-16 features] [15-0 eps_bits]
        public static final int SCALAR_BATCH_SHIFT = 32;
        public static final long SCALAR_BATCH_MASK = 0xFFFFL;
        public static final int SCALAR_FEATURES_SHIFT = 16;
        public static final long SCALAR_FEATURES_MASK = 0xFFFFL;

        // Backward
        public static final int GRAD_DX = 0;
        public static final int GRAD_DGAMMA = 1;
        public static final int GRAD_DBETA = 2;
    }

    // ========================================================================
    // 6. RMS Normalization
    // ========================================================================

    public static final class RMSNorm {
        public static final String TAG = "rmsNorm";

        public static final int X = 0;     // [batch * features]
        public static final int GAMMA = 1; // [features]
        public static final int LEN = 2;

        // Backward
        public static final int GRAD_DX = 0;
        public static final int GRAD_DGAMMA = 1;
    }

    // ========================================================================
    // 7. LSTM Single Timestep
    // ========================================================================

    /**
     * LSTM single-timestep with fused gate computation.
     *
     * @implNote Conditional bias inputs ({@link #BIAS_I}, {@link #BIAS_H}) shift
     *           from indices 5,6 (hasBias=true, len=7) to absent (hasBias=false,
     *           len=5). Backward grad return length changes accordingly.
     *           Java and both Rust backends must handle this shift identically.
     */
    public static final class LSTMStep {
        public static final String TAG = "lstmStep";

        // Without bias (len=5)
        public static final int X = 0;     // [inputSize]
        public static final int H_PREV = 1; // [hiddenSize]
        public static final int C_PREV = 2; // [hiddenSize]
        public static final int WI = 3;     // [4H * inputSize]
        public static final int WH = 4;     // [4H * hiddenSize]

        // With bias (len=7)
        public static final int BIAS_I = 5; // [4H]
        public static final int BIAS_H = 6; // [4H]

        public static final int LEN_NO_BIAS = 5;
        public static final int LEN_WITH_BIAS = 7;

        // Backward
        public static final int GRAD_DX = 0;
        public static final int GRAD_DHPREV = 1;
        public static final int GRAD_DCPREV = 2;
        public static final int GRAD_DWI = 3;
        public static final int GRAD_DWH = 4;
        public static final int GRAD_DBIASI = 5; // conditional
        public static final int GRAD_DBIASH = 6; // conditional
        /** Backward gradient count without bias */
        public static final int GRAD_LEN_NO_BIAS = 5; // DX, DHPREV, DCPREV, DWI, DWH
        /** Backward gradient count with bias */
        public static final int GRAD_LEN_WITH_BIAS = 7; // + DBIASI, DBIASH
    }

    // ========================================================================
    // 7b. GRU Timestep (Gated Recurrent Unit)
    // ========================================================================

    public static final class GRUStep {
        public static final String TAG = "gruStep";

        // Without bias (len=4)
        public static final int X = 0;      // [inputSize]
        public static final int H_PREV = 1; // [hiddenSize]
        public static final int WI = 2;     // [3H * inputSize] (r, z, n gates concatenated)
        public static final int WH = 3;     // [3H * hiddenSize]

        // With bias (len=6)
        public static final int BIAS_I = 4; // [3H]
        public static final int BIAS_H = 5; // [3H]

        public static final int LEN_NO_BIAS = 4;
        public static final int LEN_WITH_BIAS = 6;

        // Backward
        public static final int GRAD_DX = 0;
        public static final int GRAD_DHPREV = 1;
        public static final int GRAD_DWI = 2;
        public static final int GRAD_DWH = 3;
        public static final int GRAD_DBIASI = 4; // conditional
        public static final int GRAD_DBIASH = 5; // conditional
        /** Backward gradient count without bias */
        public static final int GRAD_LEN_NO_BIAS = 4; // DX, DHPREV, DWI, DWH
        /** Backward gradient count with bias */
        public static final int GRAD_LEN_WITH_BIAS = 6; // + DBIASI, DBIASH
    }

    /** Batched GRU: entire sequence in a single graph node (same inputs as GRUStep). */
    public static final class GRUBatch {
        public static final String TAG = "gruBatch";

        // Same input indices as GRUStep
        public static final int X = GRUStep.X;
        public static final int H_PREV = GRUStep.H_PREV;
        public static final int WI = GRUStep.WI;
        public static final int WH = GRUStep.WH;
        public static final int BIAS_I = GRUStep.BIAS_I;
        public static final int BIAS_H = GRUStep.BIAS_H;
        public static final int LEN_NO_BIAS = GRUStep.LEN_NO_BIAS;
        public static final int LEN_WITH_BIAS = GRUStep.LEN_WITH_BIAS;
        public static final int GRAD_DX = GRUStep.GRAD_DX;
        public static final int GRAD_DHPREV = GRUStep.GRAD_DHPREV;
        public static final int GRAD_DWI = GRUStep.GRAD_DWI;
        public static final int GRAD_DWH = GRUStep.GRAD_DWH;
        public static final int GRAD_DBIASI = GRUStep.GRAD_DBIASI;
        public static final int GRAD_DBIASH = GRUStep.GRAD_DBIASH;
    }

    // ========================================================================
    // 8. Embedding Lookup
    // ========================================================================

    public static final class Embedding {
        public static final String TAG = "embedding";

        public static final int WEIGHT = 0;  // [vocabSize * embeddingDim]
        public static final int INDICES = 1; // [numIndices] (stored as f64)
        public static final int LEN = 2;

        // Backward
        public static final int GRAD_DWEIGHT = 0;
    }

    // ========================================================================
    // 9. Max Pooling 2D
    // ========================================================================

    public static final class MaxPool2d {
        public static final String TAG = "maxpool2d";

        public static final int X = 0; // [B * H * W * C]
        public static final int LEN = 1;

        // Backward
        public static final int GRAD_DX = 0;
    }

    // ========================================================================
    // 10. Depthwise 1D Convolution
    // ========================================================================

    public static final class DepthwiseConv1d {
        public static final String TAG = "depthwiseConv1d";

        public static final int X = 0;      // [N * L * C] (NHWC-1D flat)
        public static final int WEIGHT = 1; // [kernelSize * C] (tap order k*C+c)
        public static final int LEN = 2;

        // Backward
        public static final int GRAD_DX = 0;
        public static final int GRAD_DWEIGHT = 1;
    }

    // ========================================================================
    // 11. Selective Scan (Mamba SSM)
    // ========================================================================

    public static final class SelectiveScan {
        public static final String TAG = "selectiveScan";

        public static final int U = 0;     // [seqLen * dim]
        public static final int DELTA = 1; // [seqLen * dim]
        public static final int A = 2;     // [dim * stateSize]
        public static final int B = 3;     // [seqLen * stateSize]
        public static final int C = 4;     // [seqLen * stateSize]
        public static final int D = 5;     // [dim] (optional)
        public static final int LEN = 6;
        public static final int LEN_NO_D = 5;

        // Backward
        public static final int GRAD_DU = 0;
        public static final int GRAD_DDELTA = 1;
        public static final int GRAD_DA = 2;
        public static final int GRAD_DB = 3;
        public static final int GRAD_DC = 4;
        public static final int GRAD_DD = 5; // conditional
        /** Backward gradient count (all grads, including optional D) */
        public static final int GRAD_LEN = 6;  // DU, DDELTA, DA, DB, DC, DD
        /** Backward gradient count without D */
        public static final int GRAD_LEN_NO_D = 5;
    }

    /** Selective Scan variant 2 (chunked parallel scan). */
    public static final class SelectiveScan2 {
        public static final String TAG = "selectiveScan2";
        // Same input layout as SelectiveScan; delta semantics differ
        public static final int U = SelectiveScan.U;
        public static final int DELTA = SelectiveScan.DELTA;
        public static final int A = SelectiveScan.A;
        public static final int B = SelectiveScan.B;
        public static final int C = SelectiveScan.C;
        public static final int D = SelectiveScan.D;
    }

    /** Selective Scan variant: trapezoidal rule discretization. */
    public static final class TrapezoidalScan {
        public static final String TAG = "trapezoidalScan";
        public static final int U = SelectiveScan.U;
        public static final int DELTA = SelectiveScan.DELTA;
        public static final int A = SelectiveScan.A;
        public static final int B = SelectiveScan.B;
        public static final int C = SelectiveScan.C;
        public static final int D = SelectiveScan.D;
    }

    // ========================================================================
    // Tag lookup — maps TAG string to the human-readable op name
    // ========================================================================

    /** Returns a human-readable name for a graphOpTag, or the tag itself if unknown. */
    public static String describeTag(String graphOpTag) {
        return switch (graphOpTag) {
            // BEGIN GENERATED:describeTag
            case "add" -> "Element-wise Addition";
            case "sub" -> "Element-wise Subtraction";
            case "mul" -> "Element-wise Multiplication";
            case "div" -> "Element-wise Division";
            case "addScalar" -> "Add Scalar";
            case "subScalar" -> "Subtract Scalar";
            case "mulScalar" -> "Multiply by Scalar";
            case "divScalar" -> "Divide by Scalar";
            case "rsubScalar" -> "Reverse Subtract Scalar";
            case "rdivScalar" -> "Reverse Divide Scalar";
            case "neg" -> "Negate";
            case "abs" -> "Absolute Value";
            case "sqrt" -> "Square Root";
            case "square" -> "Square";
            case "pow" -> "Power";
            case "reciprocal" -> "Reciprocal (1/x)";
            case "exp" -> "Exponential";
            case "log" -> "Natural Logarithm";
            case "relu" -> "ReLU Activation";
            case "sigmoid" -> "Sigmoid Activation";
            case "tanh" -> "Tanh Activation";
            case "gelu" -> "GELU Activation";
            case "silu" -> "SiLU/Swish Activation";
            case "mish" -> "Mish Activation";
            case "leakyRelu" -> "Leaky ReLU Activation";
            case "elu" -> "ELU Activation";
            case "selu" -> "SELU Activation";
            case "softplus" -> "Softplus Activation";
            case "hardtanh" -> "HardTanh Activation";
            case "clamp" -> "Clamp";
            case "sin" -> "Sine";
            case "cos" -> "Cosine";
            case "tan" -> "Tangent";
            case "normalize" -> "L2 Normalize";
            case "sum" -> "Sum Reduction";
            case "mean" -> "Mean Reduction";
            case "matmul" -> "Matrix Multiplication";
            case "mmul" -> "Matrix Multiply (alias)";
            case "dot" -> "Dot Product";
            case "bmm" -> "Batch Matrix Multiply";
            case "cross" -> "Cross Product";
            case "broadcast" -> "Broadcast";
            case "expand" -> "Expand";
            case "transpose" -> "Transpose";
            case "reshape" -> "Reshape";
            case "flatten" -> "Flatten";
            case "squeeze" -> "Squeeze";
            case "unsqueeze" -> "Unsqueeze";
            case "permute" -> "Permute";
            case "cat" -> "Concatenate";
            case "concat" -> "Concatenate";
            case "split" -> "Split";
            case "gather" -> "Gather";
            case "scatter" -> "Scatter";
            case "select" -> "Select";
            case "slice" -> "Slice";
            case "shape" -> "Shape";
            case "resize" -> "Resize";
            case "contiguous" -> "Contiguous";
            case "interpolate" -> "Interpolate";
            case "gridSample" -> "Grid Sample";
            case "dropout" -> "Dropout";
            case "layerNorm" -> "Layer Normalization";
            case "batchNorm" -> "Batch Normalization 1D";
            case "batchNorm2d" -> "Batch Normalization 2D";
            case "rmsNorm" -> "RMS Normalization";
            case "groupNorm" -> "Group Normalization";
            case "instanceNorm" -> "Instance Normalization";
            case "conv2d" -> "2D Convolution";
            case "convTranspose2d" -> "2D Transposed Convolution";
            case "maxpool2d" -> "Max Pooling 2D";
            case "avgpool2d" -> "Average Pooling 2D";
            case "adaptiveAvgPool2d" -> "Adaptive Average Pooling 2D";
            case "depthwiseConv1d" -> "Depthwise 1D Convolution";
            case "mha" -> "Multi-Head Attention";
            case "scaledDotProductAttention" -> "Scaled Dot-Product Attention";
            case "selectiveScan" -> "Selective Scan (Mamba SSM)";
            case "selectiveScan2" -> "Selective Scan 2 (Chunked)";
            case "trapezoidalScan" -> "Trapezoidal Scan (Mamba SSM)";
            case "embedding" -> "Embedding Lookup";
            case "lstmStep" -> "LSTM Timestep";
            case "gruStep" -> "GRU Timestep";
            case "gruBatch" -> "GRU Batched Sequence";
            case "softmax" -> "Softmax";
            case "logSoftmax" -> "Log Softmax";
            case "logSumExp" -> "Log-Sum-Exp";
            case "softmaxCrossEntropy" -> "Softmax Cross-Entropy Loss";
            case "softmaxCrossEntropySparse" -> "Sparse Softmax Cross-Entropy Loss";
            case "bceLoss" -> "Binary Cross Entropy Loss";
            case "focalLoss" -> "Focal Loss";
            case "diceLoss" -> "Dice Loss";
            case "leaf" -> "Leaf Variable";
            case "constant" -> "Constant";
            case "linear" -> "Linear (Fully Connected)";

            // END GENERATED:describeTag
            default                  -> graphOpTag;
        };
    }

    // ========================================================================
    // Fused Tag Naming — single authority for fused op tag convention
    // ========================================================================

    // BEGIN GENERATED:fusedTag
/** Fused tag naming convention. All fused tags MUST use these methods. */
public static final class FusedTag {

    /** Builds a simple fused tag: of("square", "mean") → "squareMean". */
    public static String of(String unaryTag, String reduceTag) {
        return unaryTag + Character.toUpperCase(reduceTag.charAt(0))
               + reduceTag.substring(1);
    }

    /** Builds a multi-step chain tag: ofChain(["square","addScalar","sqrt"], "mean") → "squareAddScalarSqrtMean". */
    public static String ofChain(List<String> opTags, String reduceTag) {
        if (opTags.isEmpty()) return reduceTag;
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < opTags.size(); i++) {
            String tag = opTags.get(i);
            if (i == 0) sb.append(tag);
            else sb.append(Character.toUpperCase(tag.charAt(0)))
                   .append(tag, 1, tag.length());
        }
        sb.append(Character.toUpperCase(reduceTag.charAt(0)));
        if (reduceTag.length() > 1) sb.append(reduceTag, 1, reduceTag.length());
        return sb.toString();
    }

        /** 19 unary ops for {unary}{Reduce} fusion. */
        public static final Set<String> UNARY_TAGS = Collections.unmodifiableSet(new HashSet<>(Arrays.asList(
            "mul",
            "abs",
            "square",
            "pow",
            "exp",
            "log",
            "relu",
            "sigmoid",
            "tanh",
            "gelu",
            "silu",
            "mish",
            "leakyRelu",
            "elu",
            "selu",
            "softplus",
            "hardtanh",
            "sin",
            "cos"
        )));

        /** Reduction terminators. */
        public static final Set<String> REDUCE_TAGS = Set.of("sum", "mean");

        /** Compound specials (non-{unary}{Reduce} patterned). */
        public static final Set<String> COMPOUND_SPECIALS = Set.of(
            "logSumExp",
            "softmaxCrossEntropy",
            "softmaxCrossEntropySparse",
            "bceLoss",
            "focalLoss",
            "diceLoss"
        );
    }

    // END GENERATED:fusedTag

    // BEGIN GENERATED:fusedTagRegistry
/** Registry of which fused op tags have native implementations per backend. */
public static final class FusedTagRegistry {

    /** All {unary}{Reduce} pattern tags (cartesian product). */
    public static final Set<String> ALL_PATTERN;
    static {
        Set<String> all = new HashSet<>();
        for (String u : FusedTag.UNARY_TAGS)
            for (String r : FusedTag.REDUCE_TAGS)
                all.add(FusedTag.of(u, r));
        ALL_PATTERN = Collections.unmodifiableSet(all);
    }

    // ---- GPU ----

    /** {unary}{Reduce} tags with GPU WGSL implementations.
     *  Only ops actually implemented in Rust (yishape_math_gpu/src/ops/graph.rs) belong here.
     *  Mismatched entries cause "unsupported forward op" errors at runtime. */
    public static final Set<String> GPU_PATTERN = Collections.unmodifiableSet(new HashSet<>(Arrays.asList(
            "mulSum",
            "mulMean",
            "absSum",
            "absMean",
            "squareSum",
            "squareMean",
            "powSum",
            "powMean",
            "expSum",
            "expMean",
            "logSum",
            "logMean",
            "reluSum",
            "reluMean",
            "sigmoidSum",
            "sigmoidMean",
            "tanhSum",
            "tanhMean",
            "siluSum",
            "siluMean",
            "mishSum",
            "mishMean",
            "geluSum",
            "geluMean",
            "sinSum",
            "sinMean",
            "cosSum",
            "cosMean",
            "leakyReluSum",
            "leakyReluMean",
            "seluSum",
            "seluMean",
            "eluSum",
            "eluMean",
            "hardtanhSum",
            "hardtanhMean",
            "softplusSum",
            "softplusMean"
        )));

        /** Compound specials with GPU implementations. */
        public static final Set<String> GPU_COMPOUND = Set.of("logSumExp", "softmaxCrossEntropy", "softmaxCrossEntropySparse", "bceLoss");

    /** All GPU-supported fused tags. */
    public static final Set<String> GPU_ALL;
    static {
        Set<String> s = new HashSet<>(GPU_PATTERN);
        s.addAll(GPU_COMPOUND);
        GPU_ALL = Collections.unmodifiableSet(s);
    }

    // ---- HPC ----

    /** {unary}{Reduce} tags with HPC faer implementations. */
    public static final Set<String> HPC_PATTERN = Collections.unmodifiableSet(new HashSet<>(Arrays.asList(
            "mulSum",
            "mulMean",
            "absSum",
            "absMean",
            "squareSum",
            "squareMean",
            "powSum",
            "powMean",
            "expSum",
            "expMean",
            "logSum",
            "logMean",
            "reluSum",
            "reluMean",
            "sigmoidSum",
            "sigmoidMean",
            "tanhSum",
            "tanhMean",
            "geluSum",
            "geluMean",
            "siluSum",
            "siluMean",
            "mishSum",
            "mishMean",
            "leakyReluSum",
            "leakyReluMean",
            "eluSum",
            "eluMean",
            "seluSum",
            "seluMean",
            "softplusSum",
            "softplusMean",
            "hardtanhSum",
            "hardtanhMean",
            "sinSum",
            "sinMean",
            "cosSum",
            "cosMean"
        )));

        /** Compound specials with HPC implementations. */
        public static final Set<String> HPC_COMPOUND = Set.of("logSumExp", "softmaxCrossEntropy", "softmaxCrossEntropySparse", "bceLoss", "focalLoss", "diceLoss");

    /** All HPC-supported fused tags. */
    public static final Set<String> HPC_ALL;
    static {
        Set<String> s = new HashSet<>(HPC_PATTERN);
        s.addAll(HPC_COMPOUND);
        HPC_ALL = Collections.unmodifiableSet(s);
    }
}


    // END GENERATED:fusedTagRegistry

    // ========================================================================
    // Supported operation sets — single source of truth
    // ========================================================================

    // BEGIN GENERATED:gpuOps
    /** All ops with GPU WGSL shader implementations. */
    public static final class Gpu {
        static final Set<String> BASE = Collections.unmodifiableSet(new HashSet<>(Arrays.asList(
            "abs",
            "adaptiveAvgPool2d",
            "add",
            "addScalar",
            "avgpool2d",
            "batchNorm2d",
            "broadcast",
            "cat",
            "clamp",
            "concat",
            "constant",
            "contiguous",
            "conv2d",
            "convTranspose2d",
            "cos",
            "cross",
            "depthwiseConv1d",
            "div",
            "divScalar",
            "dot",
            "dropout",
            "elu",
            "embedding",
            "exp",
            "expand",
            "flatten",
            "gather",
            "gelu",
            "gridSample",
            "groupNorm",
            "hardtanh",
            "instanceNorm",
            "interpolate",
            "layerNorm",
            "leaf",
            "leakyRelu",
            "linear",
            "log",
            "logSoftmax",
            "lstmStep",
            "matmul",
            "maxpool2d",
            "mean",
            "mha",
            "mish",
            "mmul",
            "mul",
            "mulScalar",
            "neg",
            "normalize",
            "permute",
            "pow",
            "rdivScalar",
            "relu",
            "reshape",
            "resize",
            "rmsNorm",
            "rsubScalar",
            "scaledDotProductAttention",
            "select",
            "selectiveScan",
            "selectiveScan2",
            "selu",
            "shape",
            "sigmoid",
            "silu",
            "sin",
            "slice",
            "softmax",
            "split",
            "softplus",
            "sqrt",
            "square",
            "squeeze",
            "sub",
            "subScalar",
            "sum",
            "tan",
            "tanh",
            "transpose",
            "trapezoidalScan",
            "unsqueeze"
        )));

        public static final Set<String> SUPPORTED;
        static {
            Set<String> s = new HashSet<>(BASE);
            s.addAll(FusedTagRegistry.GPU_PATTERN);
            s.add("logSumExp");
            s.add("softmaxCrossEntropy");
            s.add("softmaxCrossEntropySparse");
            s.add("bceLoss");
            SUPPORTED = Collections.unmodifiableSet(s);
        }
    }

    // END GENERATED:gpuOps

    // BEGIN GENERATED:hpcOps
    /** All ops with HPC faer-based implementations. */
    public static final class Hpc {
        static final Set<String> BASE = Collections.unmodifiableSet(new HashSet<>(Arrays.asList(
            "abs",
            "adaptiveAvgPool2d",
            "add",
            "addScalar",
            "avgpool2d",
            "batchNorm",
            "batchNorm2d",
            "bmm",
            "broadcast",
            "cat",
            "clamp",
            "concat",
            "constant",
            "contiguous",
            "conv2d",
            "convTranspose2d",
            "cos",
            "cross",
            "depthwiseConv1d",
            "div",
            "divScalar",
            "dot",
            "dropout",
            "elu",
            "embedding",
            "exp",
            "expand",
            "flatten",
            "gather",
            "gelu",
            "gridSample",
            "groupNorm",
            "hardtanh",
            "instanceNorm",
            "interpolate",
            "layerNorm",
            "leaf",
            "leakyRelu",
            "linear",
            "log",
            "logSoftmax",
            "lstmStep",
            "matmul",
            "maxpool2d",
            "mean",
            "mha",
            "mish",
            "mmul",
            "mul",
            "mulScalar",
            "neg",
            "normalize",
            "permute",
            "pow",
            "rdivScalar",
            "reciprocal",
            "relu",
            "reshape",
            "resize",
            "rmsNorm",
            "rsubScalar",
            "scaledDotProductAttention",
            "scatter",
            "select",
            "selectiveScan",
            "selectiveScan2",
            "selu",
            "shape",
            "sigmoid",
            "silu",
            "sin",
            "slice",
            "softmax",
            "split",
            "softplus",
            "sqrt",
            "square",
            "squeeze",
            "sub",
            "subScalar",
            "sum",
            "tan",
            "tanh",
            "transpose",
            "trapezoidalScan",
            "unsqueeze"
        )));

        public static final Set<String> SUPPORTED;
        static {
            Set<String> s = new HashSet<>(BASE);
            s.addAll(FusedTagRegistry.HPC_PATTERN);
            s.add("logSumExp");
            s.add("softmaxCrossEntropy");
            s.add("softmaxCrossEntropySparse");
            s.add("bceLoss");
            s.add("focalLoss");
            s.add("diceLoss");
            SUPPORTED = Collections.unmodifiableSet(s);
        }
    }

    // END GENERATED:hpcOps

    /**
     * Union of GPU + HPC tensor-supported ops.
     * Used by GraphIntegrityChecker for graph integrity validation.
     * An op must appear in GPU_TENSOR or HPC_TENSOR to pass the check.
     */
    public static final Set<String> COMMON_TENSOR;
    static {
        HashSet<String> u = new HashSet<>(Gpu.SUPPORTED);
        u.addAll(Hpc.SUPPORTED);
        COMMON_TENSOR = Collections.unmodifiableSet(u);
    }
}
