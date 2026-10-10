package com.yishape.lab.math.autodiff;

import java.io.Serializable;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.sparse.ISparseMatrix;

/**
 * Differentiable sparse matrix (reverse-mode AD).
 * 可微稀疏矩阵（反向模式自动微分）。
 *
 * <p>Primary operation is sparse-dense {@link #matmul(IDiffVector)}; the gradient is
 * computed as a dense outer product and stored in sparse format (nnz may reach rows×cols).
 * 主要运算为稀疏-稠密矩阵向量乘；梯度以稠密外积计算后按稀疏格式存储（nnz 可达 rows×cols）。</p>
 */
public interface IDiffSparseMatrix extends Serializable {

    long serialVersionUID = 1L;

    ISparseMatrix getValue();

    ISparseMatrix getGradient();

    boolean isLeaf();

    void backward();

    void backward(ISparseMatrix initialGradient);

    void zeroGradient();

    // Core: sparse @ dense
    IDiffVector matmul(IDiffVector vector);

    /**
     * Differentiable sparse-dense tensor multiply: this @ dense.
     * <p>This is an [M,N] sparse matrix. dense is an [N,K] tensor.
     * Result is [M,K] dense. Gradients: d(dense) = this^T @ gradOut;
     * d(this) is sparse outer-products per nonzero (only computed if this requires grad).
     *
     * @param dense input tensor shaped [cols(), K]
     * @return output tensor shaped [rows(), K], differentiable
     */
    IDiffTensor matmul(IDiffTensor dense);

    // Element-wise sparse ops
    IDiffSparseMatrix add(IDiffSparseMatrix other);

    IDiffSparseMatrix sub(IDiffSparseMatrix other);

    IDiffSparseMatrix mul(double scalar);

    IDiffSparseMatrix div(double scalar);

    IDiffSparseMatrix elementwiseMul(IDiffSparseMatrix other);

    IDiffSparseMatrix negate();

    IDiffSparseMatrix transpose();

    // Activations
    IDiffSparseMatrix relu();

    IDiffSparseMatrix sigmoid();

    IDiffSparseMatrix tanh();

    IDiffSparseMatrix abs();

    IDiffVector sum();

    IDiffVector mean();

    IDiffSparseMatrix grad();

    /**
     * Converts this sparse differentiable node to a dense {@link IDiffTensor}.
     * The returned tensor wraps the sparse data in a flat 2-D row-major layout.
     * Backward gradient is mapped back to this sparse node's gradient storage
     * and propagated through the upstream sparse graph.
     */
    IDiffTensor asDenseDiffTensor();
}
