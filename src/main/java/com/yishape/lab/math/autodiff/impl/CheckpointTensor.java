package com.yishape.lab.math.autodiff.impl;

import java.util.function.Consumer;
import java.util.function.Function;

import com.yishape.lab.math.autodiff.IDiffTensor;
import com.yishape.lab.math.linalg.tensor.IDoubleTensor;

/**
 * Tensor-level gradient-checkpoint node (IC2, Phase 6.5): the tensor analog of
 * {@link CheckpointVariable}. Discards intermediate activations and recomputes the forward
 * subgraph during backward to trade compute for activation memory.
 *
 * <h3>Design</h3>
 * The node stores only the forward <i>output value</i> (by copy). On backward it re-runs
 * {@code forwardFn} from the saved input reference, routing the incoming gradient into the
 * recomputed output and propagating through the recomputed subgraph. Because {@code forwardFn}
 * is a closure over the same weight leaves used in the original forward, gradients accumulate
 * onto the real parameter leaves — provided the optimizer step runs <b>after</b> backward
 * (standard training order), so weights are unchanged between forward and recompute.
 *
 * <h3>Weight-staleness caveat (unchanged from {@link CheckpointVariable})</h3>
 * If a weight leaf is mutated in place between the original forward and the checkpoint
 * backward, the recomputed subgraph uses the mutated values and the gradient is wrong. This
 * is inherent to recomputation-based checkpointing; keep optimizer steps after all backward
 * passes (or use gradient-accumulation deferral). The input is held by reference so its
 * gradient flows back through the recomputed graph.
 *
 * <h3>Shared-leaf caveat</h3>
 * The recompute runs a reentrant {@code backwardImpl} that zeroes intermediate grads in the
 * recomputed topo before propagating. A weight leaf used <b>both</b> inside the checkpointed
 * function and on another path of the main graph would have its already-accumulated grad
 * clobbered. Use checkpointing for segments whose parameters are not shared with the outer
 * graph (the usual case for stacked layers).
 */
public class CheckpointTensor extends RereDiffTensor {

    private static final long serialVersionUID = 1L;

    private final Function<IDiffTensor, IDiffTensor> forwardFn;
    private final RereDiffTensor originalInput;

    public CheckpointTensor(IDoubleTensor value, Function<IDiffTensor, IDiffTensor> forwardFn,
            RereDiffTensor originalInput) {
        super(value.toDoubleArray(), value.shape());
        this.forwardFn = forwardFn;
        this.originalInput = originalInput;
        this.isLeaf = false;
        this.opTag = "checkpoint";
        // Re-run forward from the saved input, then backward through the recomputed subgraph.
        // The recomputed graph shares the original weight leaves, so grads reach the params.
        this.backwardFn = new Consumer<RereDiffTensor>() {
            @Override
            public void accept(RereDiffTensor self) {
                double[] g = self.gradData();
                IDiffTensor recomputed = forwardFn.apply(originalInput);
                if (!(recomputed instanceof RereDiffTensor out)) {
                    throw new IllegalStateException(
                        "CheckpointTensor forwardFn must return RereDiffTensor, got "
                        + (recomputed == null ? "null" : recomputed.getClass().getName()));
                }
                if (!out.requiresGrad()) return;
                out.setGradData(g);
                // Reentrant: IN_BACKWARD_IMPL is already true, so this takes the local-topo path.
                out.backwardImpl();
            }
        };
    }
}
