package com.yishape.lab.math.autodiff.graph;

import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffTensor;
import com.yishape.lab.math.autodiff.graph.binary.TensorBinaryProtocol;
import com.yishape.lab.math.autodiff.graph.trace.GraphTrace;
import com.yishape.lab.math.autodiff.graph.trace.GraphTracer;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.HashSet;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 6.6a — isolate the byte-identity divergence between
 * {@link TensorBinaryProtocol#serializeFromTrace} and {@link TensorBinaryProtocol#serializeGraph}
 * for graphs whose ops set {@code FLAG_HAS_INPUT_SHAPES} (broadcast / matmul nodes), which the
 * simple {@code abs(mul).sum()} graph in {@link TracedGraphTest} never exercises.
 */
public class TracedGraphByteIdentityMmulTest {

    private ArrayList<RereDiffTensor> liveOrder(RereDiffTensor root) {
        ArrayList<RereDiffTensor> order = new ArrayList<>();
        root.buildTopo(order, new HashSet<>());
        return order;
    }

    private byte[] liveBytes(RereDiffTensor root) {
        ByteBuffer lb = TensorBinaryProtocol.serializeGraph(root, liveOrder(root));
        byte[] b = new byte[lb.remaining()];
        lb.get(b);
        return b;
    }

    private byte[] traceBytes(RereDiffTensor root) {
        GraphTrace trace = GraphTracer.record(root);
        assertNotNull(trace);
        return TensorBinaryProtocol.serializeFromTrace(trace);
    }

    /** Report first differing byte offset + surrounding context. */
    private static String diff(byte[] a, byte[] b) {
        if (java.util.Arrays.equals(a, b)) return "IDENTICAL";
        int n = Math.min(a.length, b.length);
        int off = -1;
        for (int i = 0; i < n; i++) {
            if (a[i] != b[i]) { off = i; break; }
        }
        if (off < 0) return "len mismatch only: live=" + a.length + " trace=" + b.length;
        return "firstDiffOff=" + off + " liveLen=" + a.length + " traceLen=" + b.length;
    }

    /** A @ B then sum-to-scalar — exercises mmul (input shapes differ from output → HAS_INPUT_SHAPES). */
    @Test
    void mmulSumByteIdentical() {
        IDiffTensor a = AD.tensor(new double[]{1, 2, 3, 4, 5, 6}, 2, 3);      // [2,3]
        IDiffTensor b = AD.tensor(new double[]{7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18}, 3, 4); // [3,4]
        RereDiffTensor root = (RereDiffTensor) a.mmul(b).sum();               // [2,4] -> scalar
        byte[] live = liveBytes(root);
        byte[] trace = traceBytes(root);
        assertEquals(live.length, trace.length, () -> "len: " + diff(live, trace));
        assertArrayEquals(live, trace, () -> "mmul+sum: " + diff(live, trace));
    }

    /** mmul + add(bias broadcast) + tanh + mean — closer to an MLP layer. */
    @Test
    void mlpLikeByteIdentical() {
        IDiffTensor x = AD.tensor(new double[]{1, 2, 3, 4}, 1, 4);            // [1,4]
        IDiffTensor w = AD.tensor(new double[]{
            1, 2, 3, 4, 5, 6, 7, 8,
            9, 10, 11, 12, 13, 14, 15, 16,
            17, 18, 19, 20, 21, 22, 23, 24}, 4, 6);                          // [4,6]
        IDiffTensor bias = AD.tensor(new double[]{0.1, 0.2, 0.3, 0.4, 0.5, 0.6}, 1, 6); // [1,6]
        RereDiffTensor root = (RereDiffTensor) x.mmul(w).add(bias).tanh().mean();
        byte[] live = liveBytes(root);
        byte[] trace = traceBytes(root);
        assertEquals(live.length, trace.length, () -> "len: " + diff(live, trace));
        assertArrayEquals(live, trace, () -> "mlp-like: " + diff(live, trace));
    }

    /** x @ w.transpose() — exercises the permute op (transpose view + backwardIndices). */
    @Test
    void mmulTransposeByteIdentical() {
        IDiffTensor x = AD.tensor(new double[]{1, 2, 3, 4}, 1, 4);            // [1,4]
        IDiffTensor w = AD.tensor(new double[]{
            1, 2, 3, 4, 5, 6, 7, 8,
            9, 10, 11, 12, 13, 14, 15, 16,
            17, 18, 19, 20, 21, 22, 23, 24}, 6, 4);                          // [6,4] -> t() -> [4,6]
        RereDiffTensor root = (RereDiffTensor) x.mmul(w.transpose()).sum();
        byte[] live = liveBytes(root);
        byte[] trace = traceBytes(root);
        assertEquals(live.length, trace.length, () -> "len: " + diff(live, trace));
        assertArrayEquals(live, trace, () -> "mmul+transpose: " + diff(live, trace));
    }
}
