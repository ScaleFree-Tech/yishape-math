package com.yishape.lab.math.autodiff.graph;

import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffTensor;
import com.yishape.lab.math.autodiff.graph.binary.TensorBinaryProtocol;
import com.yishape.lab.math.autodiff.graph.trace.GraphTrace;
import com.yishape.lab.math.autodiff.graph.trace.GraphTracer;
import com.yishape.lab.math.autodiff.graph.trace.TapeOp;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 6.6a — field-by-field diagnostic to localize the serializeFromTrace vs serializeGraph
 * divergence for an MLP-shaped graph (reshape, 1D-bias broadcast, mmul+transpose, tanh,
 * sub broadcast, square, mean, flatten). Not a contract test — a root-cause locator.
 */
public class TracedGraphMlpFieldDiffTest {

    private ArrayList<RereDiffTensor> liveOrder(RereDiffTensor root) {
        ArrayList<RereDiffTensor> order = new ArrayList<>();
        root.buildTopo(order, new HashSet<>());
        return order;
    }

    /** Per-node field comparison: reports the first TapeOp field that diverges from the live node. */
    private static String fieldDiff(RereDiffTensor root) {
        GraphTrace trace = GraphTracer.record(root);
        ArrayList<RereDiffTensor> order = new ArrayList<>();
        root.buildTopo(order, new HashSet<>());
        TapeOp[] ops = trace.ops();
        StringBuilder sb = new StringBuilder();
        if (order.size() != ops.length) {
            sb.append("LENGTH MISMATCH live=").append(order.size()).append(" trace=").append(ops.length).append("\n");
        }
        int n = Math.min(order.size(), ops.length);
        for (int i = 0; i < n; i++) {
            RereDiffTensor v = order.get(i);
            TapeOp op = ops[i];
            String liveTag = v.opTag() != null ? v.opTag() : (v.isLeaf() ? "leaf" : "unknown");
            if (!liveTag.equals(op.opTag())) sb.append(String.format("node[%d] %s opTag live=%s trace=%s%n", i, liveTag, liveTag, op.opTag()));
            int[] liveShape = v.serializationShape();
            if (!Arrays.equals(liveShape, op.shape())) sb.append(String.format("node[%d] %s shape live=%s trace=%s%n", i, liveTag, Arrays.toString(liveShape), Arrays.toString(op.shape())));
            if (v.isLeaf() != op.isLeaf()) sb.append(String.format("node[%d] %s isLeaf live=%s trace=%s%n", i, liveTag, v.isLeaf(), op.isLeaf()));
            // scalar
            double ls = v.scalarParam();
            if (Double.isNaN(ls) != Double.isNaN(op.scalar()) || (!Double.isNaN(ls) && ls != op.scalar()))
                sb.append(String.format("node[%d] %s scalar live=%s trace=%s%n", i, liveTag, ls, op.scalar()));
            double ls2 = v.scalarParam2();
            if (Double.isNaN(ls2) != Double.isNaN(op.scalar2()) || (!Double.isNaN(ls2) && ls2 != op.scalar2()))
                sb.append(String.format("node[%d] %s scalar2 live=%s trace=%s%n", i, liveTag, ls2, op.scalar2()));
            // indices
            int[] li = v.backwardIndices();
            int[] ti = op.indices();
            boolean liEmpty = li == null || li.length == 0;
            boolean tiEmpty = ti == null || ti.length == 0;
            if (liEmpty != tiEmpty || (!liEmpty && !Arrays.equals(li, ti)))
                sb.append(String.format("node[%d] %s indices live=%s trace=%s%n", i, liveTag, Arrays.toString(li), Arrays.toString(ti)));
            // inputs
            int liveValidInputs = 0;
            if (v.inputs() != null) for (RereDiffTensor inp : v.inputs()) liveValidInputs++; // posMap contains all in live order
            if (op.inputs().length != liveValidInputs)
                sb.append(String.format("node[%d] %s nInputs live=%d trace=%d%n", i, liveTag, liveValidInputs, op.inputs().length));
            // hasInputShapes: recompute live
            boolean liveHasIS = false;
            if (v.inputs() != null) {
                for (RereDiffTensor inp : v.inputs()) {
                    if (!Arrays.equals(inp.shape(), v.serializationShape())) { liveHasIS = true; break; }
                }
            }
            if (liveHasIS != op.hasInputShapes())
                sb.append(String.format("node[%d] %s hasInputShapes live=%s trace=%s%n", i, liveTag, liveHasIS, op.hasInputShapes()));
        }
        return sb.length() == 0 ? "ALL FIELDS MATCH (n=" + n + ")" : sb.toString();
    }

    private static String byteDiff(RereDiffTensor root) {
        GraphTrace trace = GraphTracer.record(root);
        ArrayList<RereDiffTensor> order = new ArrayList<>();
        root.buildTopo(order, new HashSet<>());
        ByteBuffer lb = TensorBinaryProtocol.serializeGraph(root, order);
        byte[] live = new byte[lb.remaining()]; lb.get(live);
        byte[] tr = TensorBinaryProtocol.serializeFromTrace(trace);
        if (Arrays.equals(live, tr)) return "BYTE IDENTICAL len=" + live.length;
        int off = -1;
        for (int k = 0; k < Math.min(live.length, tr.length); k++) if (live[k] != tr[k]) { off = k; break; }
        return "byteDiff liveLen=" + live.length + " traceLen=" + tr.length + " firstDiffOff=" + off;
    }

    private static double[] range(int n) {
        double[] d = new double[n];
        for (int i = 0; i < n; i++) d[i] = (i + 1) * 0.01;
        return d;
    }

    @Test
    void diagnoseMlp() {
        int inF = 8, hid = 16, outF = 4;
        // Linear(8,16): input[8] -> reshape[1,8] @ w1.t()[8,16] + bias1[16] -> [1,16]
        IDiffTensor input = AD.tensor(range(inF), inF).reshape(1, inF);
        IDiffTensor w1 = AD.tensor(range(hid * inF), hid, inF);      // [outF=16, inF=8]
        IDiffTensor b1 = AD.tensor(range(hid), hid);                  // 1D bias
        IDiffTensor h = input.mmul(w1.transpose()).add(b1).tanh();   // [1,16]
        // Linear(16,4): h[1,16] @ w2.t()[16,4] + bias2[4] -> [1,4]
        IDiffTensor w2 = AD.tensor(range(outF * hid), outF, hid);    // [outF=4, inF=16]
        IDiffTensor b2 = AD.tensor(range(outF), outF);
        IDiffTensor pred = h.mmul(w2.transpose()).add(b2);          // [1,4]
        IDiffTensor target = AD.tensor(range(outF), 1, outF);        // [1,4]
        // MSELoss: sub -> square -> mean -> flattenValue (root = flatten node's tensor)
        RereDiffTensor root = ((com.yishape.lab.math.autodiff.impl.RereDiffVector)
            pred.sub(target).square().mean().flattenValue()).tensor;

        System.out.println("BYTE: " + byteDiff(root));
        System.out.println("FIELD:\n" + fieldDiff(root));
        // Also dump the live topo node list for context.
        ArrayList<RereDiffTensor> order = liveOrder(root);
        StringBuilder list = new StringBuilder("TOPO:\n");
        for (int i = 0; i < order.size(); i++) {
            RereDiffTensor v = order.get(i);
            String tag = v.opTag() != null ? v.opTag() : (v.isLeaf() ? "leaf" : "unknown");
            list.append(String.format("  [%d] %-10s shape=%s isLeaf=%s scalar=%s%n", i, tag,
                Arrays.toString(v.serializationShape()), v.isLeaf(), v.scalarParam()));
        }
        System.out.println(list);
        // Assert just to surface output; the real signal is stdout.
        byte[] live = liveBytes(root);
        byte[] tr = traceBytes(root);
        if (!Arrays.equals(live, tr)) fail("Divergence detected — see stdout:\n" + fieldDiff(root));
    }

    private byte[] liveBytes(RereDiffTensor root) {
        ByteBuffer lb = TensorBinaryProtocol.serializeGraph(root, liveOrder(root));
        byte[] b = new byte[lb.remaining()]; lb.get(b); return b;
    }
    private byte[] traceBytes(RereDiffTensor root) {
        GraphTrace trace = GraphTracer.record(root);
        return TensorBinaryProtocol.serializeFromTrace(trace);
    }
}
