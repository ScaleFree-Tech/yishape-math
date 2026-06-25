package com.yishape.lab.math.autodiff.graph.trace;

import java.util.Arrays;

/**
 * One recorded graph node (Phase 6.6a). Captures every field the binary protocol
 * serializes per node, so a trace can be re-serialized without a live graph walk.
 *
 * @param opTag       op tag string (never null; "leaf"/"unknown" fallback applied at record time)
 * @param shape       {@code serializationShape()} — the complete shape for backend execution
 * @param inputs      slot indices of this node's inputs (only inputs present in the topo order)
 * @param inputShapes per-input {@code shape()} (NOT serializationShape) for broadcast detection;
 *                    only consulted when {@link #hasInputShapes}
 * @param hasInputShapes true iff any input shape differs from this node's output shape
 *                       (drives FLAG_HAS_INPUT_SHAPES, mirroring {@code writeNode})
 * @param isLeaf      leaf flag
 * @param scalar      scalarParam (Double.NaN sentinel = absent)
 * @param scalar2     scalarParam2 (Double.NaN sentinel = absent)
 * @param indices     backwardIndices (null/empty = absent)
 */
public record TapeOp(
    String opTag,
    int[] shape,
    int[] inputs,
    int[][] inputShapes,
    boolean hasInputShapes,
    boolean isLeaf,
    double scalar,
    double scalar2,
    int[] indices
) {
    @Override public String toString() {
        return "TapeOp{" + opTag + ", shape=" + Arrays.toString(shape)
            + ", nInputs=" + (inputs == null ? 0 : inputs.length) + (isLeaf ? ", leaf" : "") + "}";
    }
}
