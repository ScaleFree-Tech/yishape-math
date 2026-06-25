package com.yishape.lab.math.autodiff.graph.trace;

import com.yishape.lab.math.autodiff.graph.ExportShapeValidator;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;

/**
 * Records a {@link GraphTrace} from a live {@link RereDiffTensor} graph. This is the one
 * full graph walk ({@code buildTopo}) the traced path pays per topology — subsequent steps
 * replay the trace without walking the live graph.
 *
 * <p>Recording happens from an <em>intact</em> graph (one that has not been through
 * {@code backward()} yet — backward nulls intermediate {@code inputs}/{@code backwardFn}).
 * The Trainer records on the first step of a new topology, before any backward releases
 * the graph. Only {@code leaves} are retained live; intermediate structure is flattened
 * into {@link TapeOp} (intermediates don't survive backward anyway).
 *
 * <p>The recorded {@link TapeOp} fields mirror exactly what
 * {@link com.yishape.lab.math.autodiff.graph.binary.TensorBinaryProtocol} serializes per
 * node, so {@code serializeFromTrace} is byte-identical to {@code serializeGraph} for the
 * same structure.
 */
public final class GraphTracer {

    private GraphTracer() {}

    /**
     * Record a trace of the graph rooted at {@code root}.
     *
     * @param root the (intact) loss/root node
     * @return the recorded trace, or {@code null} if the graph cannot be traced (e.g. a
     *         node whose inputs were already detached — recording before backward avoids this)
     */
    public static GraphTrace record(RereDiffTensor root) {
        ArrayList<RereDiffTensor> order = new ArrayList<>();
        HashSet<RereDiffTensor> visited = new HashSet<>();
        root.buildTopo(order, visited);

        // Slot index = topo position. Used to translate live input refs → slot indices.
        Map<RereDiffTensor, Integer> posMap = new HashMap<>(order.size() * 2);
        for (int i = 0; i < order.size(); i++) posMap.put(order.get(i), i);

        long structureHash64 = ExportShapeValidator.computeStructureHash64(order);

        TapeOp[] ops = new TapeOp[order.size()];
        List<RereDiffTensor> leaves = new ArrayList<>();
        for (int i = 0; i < order.size(); i++) {
            RereDiffTensor v = order.get(i);
            ops[i] = recordOp(v, posMap);
            if (v.isLeaf()) leaves.add(v);
        }

        int lossSlot = posMap.getOrDefault(root, -1);
        if (lossSlot < 0) return null;
        return new GraphTrace(structureHash64, ops, leaves, lossSlot);
    }

    private static TapeOp recordOp(RereDiffTensor v, Map<RereDiffTensor, Integer> posMap) {
        String opTag = v.opTag() != null ? v.opTag() : (v.isLeaf() ? "leaf" : "unknown");
        int[] shape = v.serializationShape().clone();

        List<RereDiffTensor> vInputs = v.inputs();
        int[] inputSlots;
        int[][] inputShapes;
        boolean hasInputShapes = false;

        if (vInputs == null || vInputs.isEmpty()) {
            inputSlots = new int[0];
            inputShapes = new int[0][];
        } else {
            // Only inputs present in posMap are serialized (matches writeNode's posMap filter).
            int valid = 0;
            for (RereDiffTensor inp : vInputs) if (posMap.containsKey(inp)) valid++;
            inputSlots = new int[valid];
            inputShapes = new int[valid][];
            int idx = 0;
            for (RereDiffTensor inp : vInputs) {
                if (posMap.containsKey(inp)) {
                    inputSlots[idx] = posMap.get(inp);
                    // writeNode compares inp.shape() (NOT serializationShape) vs output shape.
                    int[] inShape = inp.shape();
                    inputShapes[idx] = inShape.clone();
                    if (!java.util.Arrays.equals(inShape, shape)) hasInputShapes = true;
                    idx++;
                }
            }
        }

        double scalar = v.scalarParam();
        double scalar2 = v.scalarParam2();
        int[] indices = v.backwardIndices();
        int[] indicesClone = (indices != null && indices.length > 0) ? indices.clone() : null;

        return new TapeOp(opTag, shape, inputSlots, inputShapes, hasInputShapes,
            v.isLeaf(), scalar, scalar2, indicesClone);
    }
}
