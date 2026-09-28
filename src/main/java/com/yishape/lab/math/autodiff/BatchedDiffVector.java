package com.yishape.lab.math.autodiff;

import java.util.function.Function;

import com.yishape.lab.math.linalg.IFloatMatrix;
import com.yishape.lab.math.linalg.IFloatVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;

/**
 * Batch-aware differentiable vector for single-graph vmap execution.
 *
 * <p>Wraps a flat vector of length {@code N * D} (sample-major layout) and
 * intercepts {@link #sum()} / {@link #mean()} to reduce per-sample over the
 * inner dimension {@code D}. Element-wise operations are delegated to the
 * underlying vector and re-wrapped so batch context flows through the chain.
 *
 * <p>Example: {@code v.pow(2).sum()} on a {@code BatchedDiffVector} with N=4, D=3:
 * <ol>
 *   <li>{@code pow(2)} — element-wise, produces BatchedDiffVector[N*D]</li>
 *   <li>{@code sum()} — intercepts, reshapes to [N, D], sums axis=1 → IDiffVector[N]</li>
 * </ol>
 *
 * <p>Structural operations ({@code slice}, {@code dot}, {@code broadcast},
 * {@code cat}, {@code softmax}) are unsupported — they would break the batch
 * abstraction.
 *
 * @author lteb2
 */
public final class BatchedDiffVector implements IDiffVector {

    private final IDiffVector data;
    private final int batch;
    private final int dim;

    public BatchedDiffVector(IDiffVector data, int batch, int dim) {
        this.data = data;
        this.batch = batch;
        this.dim = dim;
    }

    public IDiffVector unwrap() {
        return data;
    }

    int batchSize() {
        return batch;
    }

    int sampleDim() {
        return dim;
    }

    private IDiffVector wrap(IDiffVector result) {
        if (result == data) return this;
        if (result instanceof BatchedDiffVector bdv) return bdv;
        return new BatchedDiffVector(result, batch, dim);
    }

    // ---- batch-aware reductions ----

    @Override
    public IDiffVector sum() {
        IDiffMatrix mat = (IDiffMatrix) data.reshape(batch, dim);
        return mat.sum(1);
    }

    @Override
    public IDiffVector mean() {
        IDiffMatrix mat = (IDiffMatrix) data.reshape(batch, dim);
        return mat.sum(1).div((float) dim);
    }

    // ---- accessors ----

    @Override
    public IFloatVector getValue() {
        return data.getValue();
    }

    @Override
    public IFloatVector getGradient() {
        return data.getGradient();
    }

    @Override
    public boolean isLeaf() {
        return data.isLeaf();
    }

    @Override
    public void backward() {
        data.backward();
    }

    @Override
    public void backward(IFloatVector initialGradient) {
        data.backward(initialGradient);
    }

    @Override
    public void zeroGradient() {
        data.zeroGradient();
    }

    @Override
    public IDiffVector grad() {
        return data.grad();
    }

    @Override
    public int size() {
        return data.size();
    }

    @Override
    public double get(int i) {
        return data.get(i);
    }

    @Override
    public IDiffVector copy() {
        return new BatchedDiffVector(data.copy(), batch, dim);
    }

    @Override
    public IFloatMatrix asColumnVector() {
        return data.asColumnVector();
    }

    @Override
    public IMatrix<Float> hessianMatrix() {
        return data.hessianMatrix();
    }

    @Override
    public IMatrix<Float> reshape(int rows, int cols) {
        return data.reshape(rows, cols);
    }

    @Override
    public IDiffVector detach() { return data.detach(); }

    @Override
    public IDiffVector divideInPlace(double alpha) {
        return wrap(data.divideInPlace(alpha));
    }

    @Override
    public IDiffVector addInPlace(IDiffVector other) {
        return wrap(data.addInPlace(unwrapIfNeeded(other)));
    }

    @Override
    public IDiffVector mulInPlace(float scalar) {
        return wrap(data.mulInPlace(scalar));
    }

    // ---- IFloatVector in-place operations (delegate, no wrapping) ----

    @Override
    public IFloatVector negInPlace() {
        return data.negInPlace();
    }

    @Override
    public IFloatVector addScalarInPlace(double p) {
        return data.addScalarInPlace(p);
    }

    @Override
    public IFloatVector subScalarInPlace(double p) {
        return data.subScalarInPlace(p);
    }

    @Override
    public IFloatVector multiplyByScalarInPlace(double p) {
        return data.multiplyByScalarInPlace(p);
    }

    @Override
    public IFloatVector addInPlace(IVector<Float> vec) {
        return data.addInPlace(vec);
    }

    @Override
    public IFloatVector subInPlace(IVector<Float> vec) {
        return data.subInPlace(vec);
    }

    @Override
    public IFloatVector multiplyInPlace(IVector<Float> vec) {
        return data.multiplyInPlace(vec);
    }

    // ---- arithmetic with IDiffVector ----

    @Override
    public IDiffVector add(IDiffVector other) {
        return wrap(data.add(unwrapIfNeeded(other)));
    }

    @Override
    public IDiffVector sub(IDiffVector other) {
        return wrap(data.sub(unwrapIfNeeded(other)));
    }

    @Override
    public IDiffVector mul(IDiffVector other) {
        return wrap(data.mul(unwrapIfNeeded(other)));
    }

    @Override
    public IDiffVector div(IDiffVector other) {
        return wrap(data.div(unwrapIfNeeded(other)));
    }

    // ---- arithmetic with scalar ----

    @Override
    public IDiffVector add(float scalar) {
        return wrap(data.add(scalar));
    }

    @Override
    public IDiffVector sub(float scalar) {
        return wrap(data.sub(scalar));
    }

    @Override
    public IDiffVector mul(float scalar) {
        return wrap(data.mul(scalar));
    }

    @Override
    public IDiffVector div(float scalar) {
        return wrap(data.div(scalar));
    }

    @Override
    public IDiffVector rsub(float scalar) {
        return wrap(data.rsub(scalar));
    }

    @Override
    public IDiffVector rdiv(float scalar) {
        return wrap(data.rdiv(scalar));
    }

    // ---- unary ----

    @Override
    public IDiffVector neg() {
        return wrap(data.neg());
    }

    @Override
    public IDiffVector pow(float n) {
        return wrap(data.pow(n));
    }

    @Override
    public IFloatVector pow(double n) {
        return data.pow(n);
    }

    // ---- element-wise math ----

    @Override
    public IDiffVector exp() {
        return wrap(data.exp());
    }

    @Override
    public IDiffVector log() {
        return wrap(data.log());
    }

    @Override
    public IDiffVector sin() {
        return wrap(data.sin());
    }

    @Override
    public IDiffVector cos() {
        return wrap(data.cos());
    }

    @Override
    public IDiffVector tan() {
        return wrap(data.tan());
    }

    @Override
    public IDiffVector tanh() {
        return wrap(data.tanh());
    }

    @Override
    public IDiffVector sigmoid() {
        return wrap(data.sigmoid());
    }

    @Override
    public IDiffVector relu() {
        return wrap(data.relu());
    }

    @Override
    public IDiffVector gelu() {
        return wrap(data.gelu());
    }

    @Override
    public IDiffVector leakyRelu(float alpha) {
        return wrap(data.leakyRelu(alpha));
    }

    @Override
    public IDiffVector elu(float alpha) {
        return wrap(data.elu(alpha));
    }

    @Override
    public IDiffVector selu() {
        return wrap(data.selu());
    }

    @Override
    public IDiffVector silu() {
        return wrap(data.silu());
    }

    @Override
    public IDiffVector mish() {
        return wrap(data.mish());
    }

    @Override
    public IDiffVector softplus(float beta) {
        return wrap(data.softplus(beta));
    }

    @Override
    public IDiffVector hardtanh(float minVal, float maxVal) {
        return wrap(data.hardtanh(minVal, maxVal));
    }

    @Override
    public IDiffVector clamp(float min, float max) {
        return wrap(data.clamp(min, max));
    }

    @Override
    public IDiffVector abs() {
        return wrap(data.abs());
    }

    @Override
    public IDiffVector sqrt() {
        return wrap(data.sqrt());
    }

    @Override
    public IDiffVector square() {
        return wrap(data.square());
    }

    // ---- normalization ----

    @Override
    public IDiffVector layerNorm(IDiffVector gamma, IDiffVector beta, float eps) {
        throw unsupported("layerNorm");
    }

    @Override
    public IDiffVector batchNorm(IDiffVector gamma, IDiffVector beta, float eps) {
        throw unsupported("batchNorm");
    }

    @Override
    public IDiffVector dropout(float p) {
        return wrap(data.dropout(p));
    }

    // ---- softmax (structure-dependent on flat representation) ----

    @Override
    public IDiffVector softmax() {
        throw unsupported("softmax");
    }

    @Override
    public IDiffVector logSoftmax() {
        throw unsupported("logSoftmax");
    }

    // ---- structural ops ----

    @Override
    public IDiffVector dot(IDiffVector other) {
        throw unsupported("dot");
    }

    @Override
    public IDiffVector broadcast(int n) {
        throw unsupported("broadcast");
    }

    @Override
    public IDiffVector slice(int start, int end) {
        throw unsupported("slice");
    }

    @Override
    public IDiffVector cat(IDiffVector... others) {
        throw unsupported("cat");
    }

    // ---- IVector<Float> variants ----

    @Override
    public IDiffVector add(IVector<Float> vec) {
        return wrap(data.add(vec));
    }

    @Override
    public IDiffVector sub(IVector<Float> vec) {
        return wrap(data.sub(vec));
    }

    @Override
    public IDiffVector multiply(IVector<Float> vec) {
        return wrap(data.multiply(vec));
    }

    @Override
    public IDiffVector divide(IVector<Float> other) {
        return wrap(data.divide(other));
    }

    @Override
    public IDiffVector innerProduct(IVector<Float> vec) {
        throw unsupported("innerProduct");
    }

    @Override
    public IDiffVector dot(IVector<Float> vec) {
        throw unsupported("dot(IVector)");
    }

    @Override
    public double[] toDoubleArray() {
        return data.toDoubleArray();
    }

    @Override
    public double median() {
        return data.median();
    }

    @Override
    public double percentile(double q) {
        return data.percentile(q);
    }

    @Override
    public double mode() {
        return data.mode();
    }

    @Override
    public double normInf() {
        return data.normInf();
    }

    @Override
    public double skewness() {
        return data.skewness();
    }

    @Override
    public double kurtosis() {
        return data.kurtosis();
    }

    @Override
    public double dtw(IVector<Float> other) {
        return data.dtw(other);
    }

    @Override
    public double corr(IVector<Float> other) {
        return data.corr(other);
    }

    @Override
    public double cov(IVector<Float> other) {
        return data.cov(other);
    }

    // ---- helpers ----

    private IDiffVector unwrapIfNeeded(IDiffVector other) {
        return (other instanceof BatchedDiffVector bdv) ? bdv.data : other;
    }

    private static UnsupportedOperationException unsupported(String op) {
        return new UnsupportedOperationException(
            op + " is not supported on BatchedDiffVector. "
            + "Only element-wise operations and sum/mean reductions are allowed inside vmapped functions.");
    }
}
