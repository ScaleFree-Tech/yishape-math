package com.yishape.lab.math.autodiff;

import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Consumer;

import com.yishape.lab.math.linalg.IFloatVector;
import com.yishape.lab.math.linalg.tensor.IFloatTensor;
import com.yishape.lab.math.linalg.tensor.RereFloatTensor;
import com.yishape.lab.math.autodiff.impl.ConstantDiffTensor;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;

/**
 * Self-contained custom differentiable operation with tensor shape awareness.
 *
 * <p>Like {@link CustomOp} but forward/backward operate on {@link IFloatTensor}
 * (with shape metadata) instead of flat {@link IFloatVector}. This is the long-term
 * replacement for the flatten→CustomOp→wrap bridge pattern.</p>
 *
 * <p>Subclass and implement {@link #forward(IFloatTensor[])} and
 * {@link #backward(IFloatTensor, Object)}, then call {@link #apply(IDiffTensor...)}
 * to build computation graph nodes.</p>
 *
 * <p>Typical usage:
 * <pre>{@code
 * TensorCustomOp op = new TensorCustomOp() {
 *     protected ForwardResult forward(IFloatTensor[] inputs) {
 *         int[] inShape = inputs[0].shape(); // e.g. [C, H, W]
 *         int[] outShape = computeOutputShape(inShape);
 *         float[] out = ...;
 *         MyCtx ctx = new MyCtx(...);
 *         return new ForwardResult(new RereFloatTensor(out, outShape), ctx);
 *     }
 *     protected IFloatTensor[] backward(IFloatTensor g, Object ctx) {
 *         MyCtx c = (MyCtx) ctx;
 *         return new IFloatTensor[]{ new RereFloatTensor(dX, c.inputShape()) };
 *     }
 * };
 * IDiffTensor result = op.apply(x); // tensor in, tensor out
 * }</pre>
 */
public abstract class TensorCustomOp {

    final AtomicLong fwdCounter = new AtomicLong(0);

    // Forward-data cache: maps forward pass ID to opaque context for backward.
    private final ConcurrentHashMap<Long, Object> fwdCache = new ConcurrentHashMap<>();
    /** Sentinel for null contexts — ConcurrentHashMap cannot hold null; keeps
     *  containsKey(id) meaningful for the HIGH-13 missing-entry guard. */
    private static final Object NULL_CTX_SENTINEL = new Object();

    private void putCache(long id, Object ctx) {
        fwdCache.put(id, ctx == null ? NULL_CTX_SENTINEL : ctx);
    }

    private Object getCache(long id) {
        Object v = fwdCache.get(id);
        return v == NULL_CTX_SENTINEL ? null : v;
    }

    /**
     * Apply this operation to the given tensors.
     * Always creates a computation graph node with embedded backward.
     */
    public IDiffTensor apply(IDiffTensor... inputs) {
        RereDiffTensor[] tensorNodes = new RereDiffTensor[inputs.length];
        IFloatTensor[] rawTensors = new IFloatTensor[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            IDiffTensor in = inputs[i];
            if (in instanceof RereDiffTensor rt) {
                tensorNodes[i] = rt;
            } else if (in instanceof ConstantDiffTensor ct) {
                // Wrap non-differentiable tensor as a non-diff leaf
                tensorNodes[i] = new RereDiffTensor(ct.toFloatArray(), ct.shape());
                tensorNodes[i].setRequiresGrad(false);
            } else {
                throw new IllegalArgumentException(
                    "TensorCustomOp requires RereDiffTensor or ConstantDiffTensor, got "
                    + in.getClass().getSimpleName());
            }
            rawTensors[i] = inputs[i].detach();
        }

        ForwardResult fr = forward(rawTensors);

        long id = fwdCounter.incrementAndGet();
        putCache(id, fr.context());

        int[] outShape = fr.output().shape();
        float[] outputData = fr.output().toFloatArray();

        List<RereDiffTensor> insList = Arrays.asList(tensorNodes);
        Consumer<RereDiffTensor> backwardFn = (self) -> {
            Object ctx = getCache(id);
            // HIGH-13: MISSING cache entry (not a null-valued one!) — ops that
            // legitimately forward null context still pass; only evicted/consumed
            // entries (retainGraph double backward) fail loudly.
            if (!fwdCache.containsKey(id)) {
                throw new IllegalStateException(
                    "TensorCustomOp '" + getClass().getSimpleName() + "' backward: forward context for id="
                    + id + " is gone — fwdCache evicted or graph reused after release. "
                    + "retainGraph=true with CustomOp is not supported yet; re-run forward before backward.");
            }
            try {
                IFloatTensor gradTensor = new RereFloatTensor(self.gradData(), outShape);
                IFloatTensor[] grads = backward(gradTensor, ctx);
                // H12: fail loudly on short/mismatched gradient arrays instead of silently
                // dropping the remaining inputs' gradients.
                if (grads == null || grads.length != tensorNodes.length) {
                    throw new IllegalStateException("TensorCustomOp '" + getClass().getSimpleName()
                            + "' backward returned " + (grads == null ? 0 : grads.length)
                            + " gradient(s) for " + tensorNodes.length
                            + " input(s) — must match exactly (null element = no gradient for that input).");
                }
                for (int j = 0; j < tensorNodes.length; j++) {
                    if (grads[j] != null) {
                        float[] gData = grads[j].toFloatArray();
                        int expect = (int) tensorNodes[j].value.totalSize();
                        if (gData.length != expect) {
                            throw new IllegalStateException("TensorCustomOp '" + getClass().getSimpleName()
                                    + "' backward gradient[" + j + "] has length " + gData.length
                                    + " but input[" + j + "] has " + expect + " elements.");
                        }
                        tensorNodes[j].accGrad(gData);
                    }
                }
            } finally {
                fwdCache.remove(id);
            }
        };

        return new RereDiffTensor(outputData, outShape, insList, backwardFn, "CustomOp");
    }

    /**
     * Compute the forward pass from raw input tensors.
     * @return output tensor plus opaque context accessible in {@link #backward}.
     */
    protected abstract ForwardResult forward(IFloatTensor[] rawInputs);

    /**
     * Compute per-input gradients given the upstream gradient and saved forward context.
     * @param gradOutput upstream gradient tensor from subsequent operations
     * @param forwardContext the context object returned by {@link #forward}
     * @return per-input gradient tensors in the same order as {@link #apply} inputs;
     *         any element may be null if that input doesn't require gradients
     */
    protected abstract IFloatTensor[] backward(IFloatTensor gradOutput, Object forwardContext);

    /** Result of the forward pass: output tensor plus opaque context for backward. */
    public record ForwardResult(IFloatTensor output, Object context) {}
}
