package com.yishape.lab.math.autodiff.graph.trace;

import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import java.util.List;

/**
 * Phase 6.6a — a flat, topologically-ordered recording of one eager forward pass, used to
 * replay native graph execution without rebuilding the eager graph each training step.
 *
 * <p>A trace is recorded once per topology (keyed on the 64-bit structure hash from
 * {@link com.yishape.lab.math.autodiff.graph.ExportShapeValidator#computeStructureHash64})
 * and replayed on subsequent steps of the same topology. Replay pushes only current leaf
 * data into the recorded structure — no {@code Module.forward}, no {@code RereDiffTensor}
 * allocation, no {@code buildTopo} walk, no hash recompute.
 *
 * <p><b>Why only leaves are retained</b>: intermediate {@code RereDiffTensor} nodes are
 * detached (their {@code inputs}/{@code backwardFn} nulled) by CPU {@code backward()}
 * ({@code RereDiffTensor.backwardImpl}). They do not survive across steps. But the
 * <em>structure</em> they encoded — op tag, shape, scalar params, input connectivity — is
 * fully captured in {@link TapeOp} at recording time. Native execution reconstructs its
 * own forward from this structure + leaf data; it never touches the live intermediates.
 * Leaves ({@code Parameter} leaves + the input leaf) ARE retained: 6.1's pure path leaves
 * them intact, and {@code Parameter} caching reuses them across steps, so the recorded
 * leaf {@code RereDiffTensor} refs stay valid and only their data is refreshed per step.
 *
 * <p>Byte-identity: {@code TapeOp} captures exactly the fields
 * {@link com.yishape.lab.math.autodiff.graph.binary.TensorBinaryProtocol} writes per node
 * (op tag, serialization shape, input slot indices + per-input shapes for broadcast
 * detection, scalarParam, scalarParam2, isLeaf + leaf data, backwardIndices), so
 * {@code serializeFromTrace} produces byte-identical output to {@code serializeGraph} for
 * the same structure. A test asserts this on the warmup step.
 *
 * @param structureHash64 authoritative topology key (leaf data values excluded — stable across steps)
 * @param ops             nodes in topological order; slot index = position in this array
 * @param leaves          the live leaf {@code RereDiffTensor} from the recording forward,
 *                        in topological order (aligned with the leaf slots in {@code ops}).
 *                        Retained across steps; only their data is refreshed on replay.
 * @param lossSlot        the output slot index of the loss/root node
 */
public record GraphTrace(
    long structureHash64,
    TapeOp[] ops,
    List<RereDiffTensor> leaves,
    int lossSlot,
    /** Indices into {@code leaves} that are weight/parameter leaves (Adam-updated), in leaf order.
     *  null = unknown (fall back to positional heuristic). */
    java.util.List<Integer> weightLeafIndices
) {
    /** Number of leaf slots (== {@code leaves.size()}). */
    public int leafCount() { return leaves.size(); }

    /** Convenience constructor without weight leaf info (backward compatible). */
    public GraphTrace(long structureHash64, TapeOp[] ops, List<RereDiffTensor> leaves, int lossSlot) {
        this(structureHash64, ops, leaves, lossSlot, null);
    }

    /** Return a new trace with weight leaf indices set. */
    public GraphTrace withWeightLeafIndices(java.util.List<Integer> indices) {
        return new GraphTrace(structureHash64, ops, leaves, lossSlot, indices);
    }
}
