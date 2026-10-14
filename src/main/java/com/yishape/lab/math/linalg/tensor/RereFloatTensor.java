package com.yishape.lab.math.linalg.tensor;

import com.yishape.lab.math.compute.FloatVectorComputer;
import com.yishape.lab.math.compute.FloatFlatGemm;
import com.yishape.lab.math.compute.ops.BinaryOperation;
import com.yishape.lab.math.compute.ops.UniversalOperation;
import com.yishape.lab.math.linalg.IFloatVector;
import com.yishape.lab.math.linalg.IFloatMatrix;
import com.yishape.lab.math.linalg.Linalg;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Float unary operator (avoids boxing vs java.util.function). */
@FunctionalInterface
interface FloatUnaryOp {
    float apply(float value);
}

/** Float binary operator (avoids boxing vs java.util.function). */
@FunctionalInterface
interface FloatBinaryOp {
    float apply(float a, float b);
}



/**
 * 基于 stride 的单精度张量实现.
 * <p>
 * 核心：flat float[] + TensorShape + int[] strides + int offset.
 * 视图操作（permute/slice/expand）通过修改 strides/offset 实现零拷贝.
 */
public class RereFloatTensor implements IFloatTensor {

    // ==================== 字段 ====================

    protected final float[] data;
    protected TensorShape shape;
    protected int[] strides;
    protected int offset;
    private boolean ownsData = true;
    /** 布局标签（边界声明，默认 UNKNOWN；新张量默认无标签=形状类 op 自动剥离语义）。 */
    private volatile TensorLayout layout = TensorLayout.UNKNOWN;
    private static final FloatVectorComputer COMPUTER = new FloatVectorComputer();

    // ==================== 构造方法 ====================

    /** 主构造：新分配连续数据 */
    public RereFloatTensor(float[] data, int... shape) {
        validateShape(data.length, shape);
        this.data = data;
        this.shape = new TensorShape(shape);
        this.strides = TensorShape.computeCStrides(shape);
        this.offset = 0;
    }

    /** 视图构造：共享数据 */
    RereFloatTensor(float[] data, int offset, int[] shape, int[] strides) {
        this(data, offset, shape, strides, false);
    }

    /** 视图构造：共享数据 + ownsData 标志 */
    RereFloatTensor(float[] data, int offset, int[] shape, int[] strides, boolean ownsData) {
        if (shape.length != strides.length) {
            throw new IllegalArgumentException("shape and strides must have same length");
        }
        long expectedSize = 1;
        for (int d : shape) expectedSize *= d;
        if (expectedSize == 0) expectedSize = data.length;
        this.data = data;
        this.shape = new TensorShape(shape);
        this.strides = strides.clone();
        this.offset = offset;
        this.ownsData = ownsData;
    }

    /** View constructor with TensorShape */
    RereFloatTensor(float[] data, int offset, TensorShape shape) {
        this(data, offset, shape.shape(), shape.strides());
    }

    // ==================== Shape 查询 ====================

    @Override
    public int rank() { return shape.rank(); }

    @Override
    public int[] shape() { return shape.shape(); }

    @Override
    public TensorLayout layout() {
        return layout;
    }

    @Override
    public IFloatTensor withLayout(TensorLayout layout) {
        // 标签是附注元数据：set + 返回 this（形状语义变化的 op 产出新实例，天然回 UNKNOWN）
        this.layout = layout == null ? TensorLayout.UNKNOWN : layout;
        return this;
    }

    @Override
    public int dim(int axis) { return shape.dim(axis); }

    @Override
    public long totalSize() { return shape.totalSize(); }

    @Override
    public int[] strides() { return strides.clone(); }

    @Override
    public int stride(int axis) { return shape.stride(axis); }

    @Override
    public int offset() { return offset; }

    @Override
    public boolean isContiguous() {
        return Arrays.equals(strides, TensorShape.computeCStrides(shape()));
    }

    @Override
    public float item() {
        if (totalSize() != 1) {
            throw new IllegalStateException("item() requires exactly 1 element, got " + totalSize());
        }
        return data[offset];
    }

    // ==================== 元素访问 ====================

    @Override
    public float get(int... indices) {
        if (indices.length != rank()) {
            throw new IllegalArgumentException("get: indices length " + indices.length + " != rank " + rank());
        }
        long idx = offset;
        for (int i = 0; i < indices.length; i++) {
            idx += indices[i] * (long) strides[i];
        }
        return data[(int) idx];
    }

    @Override
    public IFloatTensor set(float value, int... indices) {
        long idx = offset;
        for (int i = 0; i < indices.length; i++) {
            idx += indices[i] * (long) strides[i];
        }
        data[(int) idx] = value;
        return this;
    }

    @Override
    public IFloatTensor fill(float value) {
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            Arrays.fill(data, value);
        } else {
            int nElem = (int) totalSize();
            for (int i = 0; i < nElem; i++) {
                linearSet(i, value);
            }
        }
        return this;
    }

    @Override
    public float[] toFloatArray() {
        // Only skip materialization when this tensor OWNS its data: contiguous C-order
        // strides matching the shape, zero offset, and full data buffer. A view created
        // by reshape/permute/slice shares the parent's backing array but has different
        // strides; returning data.clone() would yield the FULL backing array (wrong size
        // for downstream ops like CustomOp.tensorApply).
        int[] expectedStrides = TensorShape.computeCStrides(shape());
        if (isContiguous() && offset == 0 && totalSize() == data.length
            && Arrays.equals(strides, expectedStrides)) {
            return data.clone();
        }
        int n = (int) totalSize();
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            out[i] = linearGet(i);
        }
        return out;
    }

    /**
     * Returns the raw backing float[] array. No copy.
     * Caller must not modify without understanding view semantics.
     */
    public float[] getFloatStorageData() { return data; }

    /**
     * Returns true if this tensor owns its backing data array.
     */
    public boolean ownsData() { return ownsData; }

    /**
     * Return data as a contiguous row-major flat array.
     * If already contiguous with offset==0, returns a clone of the internal data.
     * Otherwise materializes via toFloatArray().
     */
    private float[] toContiguousFlat() {
        if (isContiguous() && offset == 0 && (int) totalSize() == data.length) {
            return data.clone();
        }
        return toFloatArray();
    }

    // ==================== 线性索引（stride 遍历） ====================

    public long linearToOffset(long flatIndex) {
        long off = offset;
        long remaining = flatIndex;
        for (int i = rank() - 1; i >= 0; i--) {
            long idx = remaining % dim(i);
            off += idx * strides[i];
            remaining /= dim(i);
        }
        return off;
    }

    public float linearGet(long flatIndex) {
        return data[(int) linearToOffset(flatIndex)];
    }

    public void linearSet(long flatIndex, float value) {
        data[(int) linearToOffset(flatIndex)] = value;
    }

    // ==================== 视图操作（零拷贝） ====================

    @Override
    public IFloatTensor permute(int... dims) {
        int r = rank();
        if (dims.length != r) {
            throw new IllegalArgumentException("permute dims length " + dims.length + " != rank " + r);
        }
        int[] newShape = new int[r];
        int[] newStrides = new int[r];
        for (int i = 0; i < r; i++) {
            int ax = dims[i];
            if (ax < 0) ax += r;
            newShape[i] = shape.dim(ax);
            newStrides[i] = strides[ax];
        }
        return new RereFloatTensor(data, offset, newShape, newStrides);
    }

    @Override
    public IFloatTensor transpose(int dim0, int dim1) {
        int r = rank();
        if (dim0 < 0) dim0 += r;
        if (dim1 < 0) dim1 += r;
        int[] dims = new int[r];
        for (int i = 0; i < r; i++) dims[i] = i;
        dims[dim0] = dim1;
        dims[dim1] = dim0;
        return permute(dims);
    }

    @Override
    public IFloatTensor transpose() {
        if (rank() != 2) {
            throw new UnsupportedOperationException("transpose() requires 2D tensor");
        }
        return transpose(0, 1);
    }

    @Override
    public IFloatTensor squeeze(int... dims) {
        if (dims.length == 0) {
            // 去除所有 size==1 的维度
            int[] newShape = Arrays.stream(shape()).filter(d -> d != 1).toArray();
            int[] newStrides = new int[newShape.length];
            int idx = 0;
            for (int i = 0; i < rank(); i++) {
                if (dim(i) != 1) {
                    newStrides[idx++] = strides[i];
                }
            }
            if (newShape.length == 0) {
                return new RereFloatTensor(data, offset, new int[]{1}, new int[]{1});
            }
            return new RereFloatTensor(data, offset, newShape, newStrides);
        }
        boolean[] remove = new boolean[rank()];
        for (int ax : dims) {
            if (ax < 0) ax += rank();
            if (dim(ax) != 1) {
                throw new IllegalArgumentException("Cannot squeeze dim " + ax + " with size " + dim(ax));
            }
            remove[ax] = true;
        }
        int newRank = rank() - dims.length;
        int[] newShape = new int[newRank];
        int[] newStrides = new int[newRank];
        int idx = 0;
        for (int i = 0; i < rank(); i++) {
            if (!remove[i]) {
                newShape[idx] = dim(i);
                newStrides[idx] = strides[i];
                idx++;
            }
        }
        if (newRank == 0) {
            return new RereFloatTensor(data, offset, new int[]{1}, new int[]{1});
        }
        return new RereFloatTensor(data, offset, newShape, newStrides);
    }

    @Override
    public IFloatTensor unsqueeze(int axis) {
        int r = rank();
        if (axis < 0) axis = r + 1;
        if (axis < 0 || axis > r) {
            throw new IllegalArgumentException("Invalid unsqueeze axis: " + axis);
        }
        int[] newShape = new int[r + 1];
        int[] newStrides = new int[r + 1];
        for (int i = 0; i < axis; i++) {
            newShape[i] = dim(i);
            newStrides[i] = strides[i];
        }
        newShape[axis] = 1;
        newStrides[axis] = 0; // 广播时可沿此维度扩展
        for (int i = axis; i < r; i++) {
            newShape[i + 1] = dim(i);
            newStrides[i + 1] = strides[i];
        }
        return new RereFloatTensor(data, offset, newShape, newStrides);
    }

    @Override
    public IFloatTensor slice(int dim, long start, long end) {
        int[] newShape = shape().clone();
        if (dim < 0) dim += rank();
        int dimSize = newShape[dim];
        if (start < 0) start += dimSize;
        if (end < 0) end += dimSize;
        if (start < 0 || start >= dimSize)
            throw new IndexOutOfBoundsException("start out of bounds: " + start + " for dim size " + dimSize);
        if (end < start || end > dimSize)
            throw new IndexOutOfBoundsException("end out of bounds: " + end + " for dim size " + dimSize);
        newShape[dim] = (int) (end - start);
        int newOffset = offset + (int) (start * strides[dim]);
        return new RereFloatTensor(data, newOffset, newShape, strides);
    }

    @Override
    public IFloatTensor narrow(int dim, long start, long length) {
        return slice(dim, start, start + length);
    }

    @Override
    public IFloatTensor select(int dim, long index) {
        if (dim < 0) dim += rank();
        int newLen = rank() - 1;
        int[] newShape = new int[newLen];
        int[] newStrides = new int[newLen];
        int idx = 0;
        for (int i = 0; i < rank(); i++) {
            if (i != dim) {
                newShape[idx] = dim(i);
                newStrides[idx] = strides[i];
                idx++;
            }
        }
        int newOffset = offset + (int) index * strides[dim];
        if (newLen == 0) {
            // 返回标量
            return new RereFloatTensor(data, newOffset, new int[]{1}, new int[]{1});
        }
        return new RereFloatTensor(data, newOffset, newShape, newStrides);
    }

    @Override
    public IFloatTensor flatten(int startDim, int endDim) {
        int r = rank();
        if (startDim < 0) startDim += r;
        if (endDim < 0) endDim += r;
        if (!isContiguous()) {
            // 非连续：先 materialize
            return contiguous().flatten(startDim, endDim);
        }
        int flatDim = 1;
        for (int i = startDim; i <= endDim; i++) {
            flatDim *= dim(i);
        }
        int newRank = r - (endDim - startDim);
        int[] newShape = new int[newRank];
        int[] newStrides = new int[newRank];
        int idx = 0;
        for (int i = 0; i < startDim; i++) {
            newShape[idx] = dim(i);
            newStrides[idx] = strides[i];
            idx++;
        }
        newShape[idx] = flatDim;
        newStrides[idx] = (endDim + 1 < r) ? strides[endDim + 1] * dim(endDim + 1) : 1;
        idx++;
        for (int i = endDim + 1; i < r; i++) {
            newShape[idx] = dim(i);
            newStrides[idx] = strides[i];
            idx++;
        }
        return new RereFloatTensor(data, offset, newShape, newStrides);
    }

    @Override
    public IFloatTensor expand(int... shape) {
        int[] current = shape();
        int[] currentStrides = strides;
        // Support rank expansion: left-pad current shape with 1s to match target rank
        if (shape.length != current.length) {
            if (shape.length < current.length) {
                throw new IllegalArgumentException("expand: target rank " + shape.length + " < current rank " + current.length);
            }
            int diff = shape.length - current.length;
            int[] padded = new int[shape.length];
            int[] paddedStrides = new int[shape.length];
            for (int i = 0; i < diff; i++) {
                padded[i] = 1;
                paddedStrides[i] = 0;
            }
            System.arraycopy(current, 0, padded, diff, current.length);
            System.arraycopy(currentStrides, 0, paddedStrides, diff, currentStrides.length);
            current = padded;
            currentStrides = paddedStrides;
        }
        int[] newStrides = currentStrides.clone();
        int[] newShape = shape.clone();
        for (int i = 0; i < shape.length; i++) {
            if (shape[i] == current[i]) {
                // keep stride
            } else if (current[i] == 1) {
                newStrides[i] = 0; // broadcast
            } else {
                throw new IllegalArgumentException("expand: dim " + i + " size " + current[i] + " cannot expand to " + shape[i]);
            }
        }
        return new RereFloatTensor(data, offset, newShape, newStrides);
    }

    @Override
    public IFloatTensor contiguous() {
        if (isContiguous() && offset == 0 && totalSize() == data.length) {
            return this;
        }
        int n = (int) totalSize();
        // Exact-size allocation: the old FloatContiguousPool round-trip handed
        // out power-of-2 buffers (a full copy to trim) and never released, so
        // it cost an extra allocation+copy per call and saved nothing.
        float[] result = new float[n];
        for (int i = 0; i < n; i++) {
            result[i] = linearGet(i);
        }
        return new RereFloatTensor(result, shape());
    }

    @Override
    public IFloatTensor tile(int... repeats) {
        if (repeats.length != rank()) {
            throw new IllegalArgumentException("tile: repeats length " + repeats.length + " != rank " + rank());
        }
        int[] resultShape = new int[rank()];
        long total = 1;
        for (int i = 0; i < rank(); i++) {
            resultShape[i] = dim(i) * repeats[i];
            total *= resultShape[i];
        }
        float[] result = new float[Math.toIntExact(total)];
        int[] indices = new int[rank()];
        int[] srcIndices = new int[rank()];
        for (long flat = 0; flat < total; flat++) {
            long remaining = flat;
            for (int j = rank() - 1; j >= 0; j--) {
                indices[j] = (int) (remaining % resultShape[j]);
                remaining /= resultShape[j];
                srcIndices[j] = indices[j] % dim(j);
            }
            result[(int) flat] = get(srcIndices);
        }
        return new RereFloatTensor(result, resultShape);
    }

    @Override
    public IFloatTensor broadcastTo(int... targetShape) {
        int[] current = shape();
        int[] resultStrides = new int[targetShape.length];
        int[] resultShape = new int[targetShape.length];
        int diff = targetShape.length - current.length;
        for (int i = 0; i < diff; i++) {
            resultShape[i] = targetShape[i];
            resultStrides[i] = 0;
        }
        for (int i = 0; i < current.length; i++) {
            int ax = diff + i;
            resultShape[ax] = targetShape[ax];
            if (current[i] == 1) {
                resultStrides[ax] = 0;
            } else {
                resultStrides[ax] = strides[i];
            }
        }
        return new RereFloatTensor(data, offset, resultShape, resultStrides);
    }

    @Override
    public IFloatTensor reshape(int... newShape) {
        long newSize = 1;
        newShape = shape.inferReshape(newShape);
        for (int d : newShape) newSize *= d;
        if (newSize != totalSize()) {
            throw new IllegalArgumentException("Cannot reshape " + java.util.Arrays.toString(shape())
                    + " (total " + totalSize() + ") to " + java.util.Arrays.toString(newShape)
                    + " (total " + newSize + ")");
        }
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            return new RereFloatTensor(data, offset, newShape,
                TensorShape.computeCStrides(newShape));
        }
        // 非连续：materialize 后再 reshape
        return contiguous().reshape(newShape);
    }

    // ==================== 逐元素运算（一元） ====================

    /**
     * SIMD-accelerated universal operation (matches RereDoubleTensor.universalOp).
     * Returns a new float[] with the result.
     */
    public float[] universalOp(UniversalOperation op, float scalar) {
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            return COMPUTER.universalOperate(data, op, scalar);
        }
        float[] flat = toFloatArray();
        return COMPUTER.universalOperate(flat, op, scalar);
    }

    private IFloatTensor applyUnary(FloatUnaryOp op) {
        int n = (int) totalSize();
        if (isContiguous() && offset == 0 && n == data.length) {
            float[] result = new float[n];
            for (int i = 0; i < n; i++) result[i] = op.apply(data[i]);
            return new RereFloatTensor(result, shape());
        }
        float[] result = new float[n];
        for (int i = 0; i < n; i++) result[i] = op.apply(linearGet(i));
        return new RereFloatTensor(result, shape());
    }

    @Override public IFloatTensor neg() {
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            return new RereFloatTensor(COMPUTER.negate(data), shape());
        }
        return applyUnary(v -> -v);
    }
    @Override public IFloatTensor abs() {
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            return new RereFloatTensor(COMPUTER.universalOperate(data, UniversalOperation.ABS, 0), shape());
        }
        return applyUnary(v -> (float) Math.abs(v));
    }
    @Override public IFloatTensor sqrt() {
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            return new RereFloatTensor(COMPUTER.universalOperate(data, UniversalOperation.SQRT, 0), shape());
        }
        return applyUnary(v -> (float) Math.sqrt(v));
    }
    @Override public IFloatTensor exp() {
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            return new RereFloatTensor(COMPUTER.universalOperate(data, UniversalOperation.EXP, 0), shape());
        }
        return applyUnary(v -> (float) Math.exp(v));
    }
    @Override public IFloatTensor log() {
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            return new RereFloatTensor(COMPUTER.universalOperate(data, UniversalOperation.LOG, 0), shape());
        }
        return applyUnary(v -> (float) Math.log(v));
    }
    @Override public IFloatTensor sin() {
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            return new RereFloatTensor(COMPUTER.universalOperate(data, UniversalOperation.SIN, 0), shape());
        }
        return applyUnary(v -> (float) Math.sin(v));
    }
    @Override public IFloatTensor cos() {
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            return new RereFloatTensor(COMPUTER.universalOperate(data, UniversalOperation.COS, 0), shape());
        }
        return applyUnary(v -> (float) Math.cos(v));
    }
    @Override public IFloatTensor tan() {
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            return new RereFloatTensor(COMPUTER.universalOperate(data, UniversalOperation.TAN, 0), shape());
        }
        return applyUnary(v -> (float) Math.tan(v));
    }
    @Override public IFloatTensor square() {
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            return new RereFloatTensor(COMPUTER.universalOperate(data, UniversalOperation.POW, 2.0f), shape());
        }
        return applyUnary(v -> v * v);
    }
    @Override public IFloatTensor sigmoid() {
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            return new RereFloatTensor(COMPUTER.universalOperate(data, UniversalOperation.SIGMOID, 0), shape());
        }
        return applyUnary(v -> (float)(1.0 / (1.0 + Math.exp(-v))));
    }
    @Override public IFloatTensor relu() {
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            return new RereFloatTensor(COMPUTER.universalOperate(data, UniversalOperation.RELU, 0), shape());
        }
        return applyUnary(v -> v > 0 ? v : 0);
    }
    @Override public IFloatTensor tanh() {
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            return new RereFloatTensor(COMPUTER.universalOperate(data, UniversalOperation.TANH, 0), shape());
        }
        return applyUnary(v -> (float) Math.tanh(v));
    }
    @Override public IFloatTensor gelu() {
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            return new RereFloatTensor(COMPUTER.universalOperate(data, UniversalOperation.GELU, 0), shape());
        }
        return applyUnary(x -> {
            float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
            return 0.5f * x * (1f + (float) Math.tanh(inner));
        });
    }
    @Override public IFloatTensor leakyRelu(float alpha) {
        return applyUnary(x -> x >= 0 ? x : alpha * x);
    }
    @Override public IFloatTensor elu(float alpha) {
        return applyUnary(x -> (float)(x >= 0 ? x : alpha * (Math.exp(x) - 1)));
    }
    @Override public IFloatTensor selu() {
        float alpha = 1.6732632f, scale = 1.0507010f;
        return applyUnary(x -> (float)(scale * (x >= 0 ? x : alpha * (Math.exp(x) - 1))));
    }
    @Override public IFloatTensor silu() {
        return applyUnary(x -> (float)(x / (1.0 + Math.exp(-x))));
    }
    @Override public IFloatTensor mish() {
        return applyUnary(x -> (float)(x * Math.tanh(Math.log(1.0 + Math.exp(x)))));
    }
    @Override public IFloatTensor softplus(float beta) {
        return applyUnary(x -> {
            float bx = beta * x;
            return bx > 20 ? x : (float)(Math.log(1.0 + Math.exp(bx)) / beta);
        });
    }
    @Override public IFloatTensor hardtanh(float minVal, float maxVal) {
        return applyUnary(x -> (float) Math.min(Math.max(x, minVal), maxVal));
    }
    @Override public IFloatTensor erf() {
        return applyUnary(x -> (float) RereFloatTensor.erfApprox(x));
    }
    private static float erfApprox(float x) {
        float a1 = 0.254829592f, a2 = -0.284496736f, a3 = 1.421413741f;
        float a4 = -1.453152027f, a5 = 1.061405429f, p = 0.3275911f;
        int sign = x < 0 ? -1 : 1;
        x = Math.abs(x);
        float t = 1.0f / (1.0f + p * x);
        float y = 1.0f - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * (float) Math.exp(-x * x);
        return sign * y;
    }
    @Override public IFloatTensor pow(float n) { return applyUnary(v -> (float) Math.pow(v, n)); }

    @Override public IFloatTensor round() { return applyUnary(v -> (float) Math.round(v)); }
    @Override public IFloatTensor floor() { return applyUnary(v -> (float) Math.floor(v)); }
    @Override public IFloatTensor ceil() { return applyUnary(v -> (float) Math.ceil(v)); }
    @Override public IFloatTensor sign() { return applyUnary(v -> v > 0 ? 1f : v < 0 ? -1f : 0f); }

    @Override
    public IFloatTensor clamp(float min, float max) {
        return applyUnary(v -> (float) Math.max(min, Math.min(max, v)));
    }

    // ==================== 逐元素运算（标量） ====================

    @Override public IFloatTensor add(float scalar) {
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            return new RereFloatTensor(COMPUTER.binaryOperate(data, scalar, BinaryOperation.ADD), shape());
        }
        return applyUnary(v -> v + scalar);
    }
    @Override public IFloatTensor sub(float scalar) {
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            return new RereFloatTensor(COMPUTER.binaryOperate(data, scalar, BinaryOperation.SUBTRACT), shape());
        }
        return applyUnary(v -> v - scalar);
    }
    @Override public IFloatTensor mul(float scalar) {
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            return new RereFloatTensor(COMPUTER.binaryOperate(data, scalar, BinaryOperation.MULTIPLY), shape());
        }
        return applyUnary(v -> v * scalar);
    }
    @Override public IFloatTensor div(float scalar) {
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            return new RereFloatTensor(COMPUTER.binaryOperate(data, scalar, BinaryOperation.DIVIDE), shape());
        }
        return applyUnary(v -> v / scalar);
    }

    // ==================== 逐元素运算（张量 + 广播） ====================

    @Override
    public IFloatTensor add(IFloatTensor other) {
        if (other instanceof RereFloatTensor rt && isContiguous() && offset == 0
                && rt.isContiguous() && rt.offset == 0 && data.length == rt.data.length
                && java.util.Arrays.equals(shape(), rt.shape())) {
            return new RereFloatTensor(COMPUTER.binaryOperate(data, rt.data, BinaryOperation.ADD), shape());
        }
        return elementWiseBinary(other, Float::sum);
    }

    @Override
    public IFloatTensor sub(IFloatTensor other) {
        if (other instanceof RereFloatTensor rt && isContiguous() && offset == 0
                && rt.isContiguous() && rt.offset == 0 && data.length == rt.data.length
                && java.util.Arrays.equals(shape(), rt.shape())) {
            return new RereFloatTensor(COMPUTER.binaryOperate(data, rt.data, BinaryOperation.SUBTRACT), shape());
        }
        return elementWiseBinary(other, (a, b) -> a - b);
    }

    @Override
    public IFloatTensor mul(IFloatTensor other) {
        if (other instanceof RereFloatTensor rt && isContiguous() && offset == 0
                && rt.isContiguous() && rt.offset == 0 && data.length == rt.data.length
                && java.util.Arrays.equals(shape(), rt.shape())) {
            return new RereFloatTensor(COMPUTER.binaryOperate(data, rt.data, BinaryOperation.MULTIPLY), shape());
        }
        return elementWiseBinary(other, (a, b) -> a * b);
    }

    @Override
    public IFloatTensor div(IFloatTensor other) {
        if (other instanceof RereFloatTensor rt && isContiguous() && offset == 0
                && rt.isContiguous() && rt.offset == 0 && data.length == rt.data.length
                && java.util.Arrays.equals(shape(), rt.shape())) {
            return new RereFloatTensor(COMPUTER.binaryOperate(data, rt.data, BinaryOperation.DIVIDE), shape());
        }
        return elementWiseBinary(other, (a, b) -> a / b);
    }

    /**
     * Materialize any {@link IFloatTensor} as a {@link RereFloatTensor}.
     * Foreign impls ({@code ConstantDiffTensor}, other wrappers) return themselves
     * from {@code broadcastTo}, so a raw cast would CCE — copy their raw data once.
     */
    private static RereFloatTensor asRereFloatTensor(IFloatTensor t) {
        return t instanceof RereFloatTensor rt ? rt
            : new RereFloatTensor(t.toFloatArray(), t.shape());
    }

    private IFloatTensor elementWiseBinary(IFloatTensor other, FloatBinaryOp op) {
        int[] shapeA = shape();
        int[] shapeB = other.shape();
        int[] resultShape = TensorShape.broadcastShape(shapeA, shapeB);
        long total = 1;
        for (int d : resultShape) total *= d;
        float[] result = new float[Math.toIntExact(total)];
        int rank = resultShape.length;

        // 对齐两个输入到结果秩（foreign IFloatTensor 先物化，避免盲转 RereFloatTensor）
        RereFloatTensor aAligned = asRereFloatTensor(broadcastTo(resultShape));
        RereFloatTensor bAligned = asRereFloatTensor(other.broadcastTo(resultShape));

        for (long i = 0; i < total; i++) {
            long remaining = i;
            long aOff = aAligned.offset;
            long bOff = bAligned.offset;
            for (int j = rank - 1; j >= 0; j--) {
                int idx = (int) (remaining % resultShape[j]);
                remaining /= resultShape[j];
                aOff += idx * (long) aAligned.strides[j];
                bOff += idx * (long) bAligned.strides[j];
            }
            result[(int) i] = op.apply(aAligned.data[(int) aOff], bAligned.data[(int) bOff]);
        }
        return new RereFloatTensor(result, resultShape);
    }

    // ==================== 归约 ====================

    @Override
    public IFloatTensor sum(int dim, boolean keepdim) {
        if (dim < 0) dim += rank();
        int outer = 1;
        for (int i = 0; i < dim; i++) outer *= dim(i);
        int reduce = dim(dim);
        int inner = 1;
        for (int i = dim + 1; i < rank(); i++) inner *= dim(i);

        int[] newShape;
        if (keepdim) {
            newShape = shape().clone();
            newShape[dim] = 1;
        } else {
            newShape = new int[rank() - 1];
            int idx = 0;
            for (int i = 0; i < rank(); i++) {
                if (i != dim) newShape[idx++] = dim(i);
            }
        }
        float[] result = new float[Math.toIntExact(computeSize(newShape))];

        // Iterate OUTPUT in C-order to match result[] layout
        int resultLen = result.length;
        for (int k = 0; k < resultLen; k++) {
            int[] outPos = flatToIndex(k, newShape);
            int oIdx = 0;
            for (int j = 0; j < dim; j++) oIdx = oIdx * dim(j) + outPos[j];
            int iIdx = 0;
            // inner dims: use C-order strides (same as reduceDim).
            int innerCount = rank() - dim - 1;
            if (innerCount > 0) {
                int innerStart = keepdim ? dim + 1 : dim;
                int[] mult = new int[innerCount];
                int s = 1;
                for (int p = innerCount - 1; p >= 0; p--) {
                    mult[p] = s;
                    s = s * dim(dim + 1 + p);
                }
                for (int p = 0; p < innerCount; p++) {
                    iIdx = iIdx + mult[p] * outPos[innerStart + p];
                }
            }
            float sum = 0;
            for (int r = 0; r < reduce; r++) {
                sum += getStrided(oIdx, dim, r, iIdx);
            }
            result[k] = sum;
        }
        return new RereFloatTensor(result, newShape);
    }

    @Override
    public IFloatTensor mean(int dim, boolean keepdim) {
        IFloatTensor s = sum(dim, keepdim);
        return s.div(this.dim(dim));
    }

    @Override
    public IFloatTensor max(int dim, boolean keepdim) {
        if (dim < 0) dim += rank();
        return reduceDim(dim, keepdim, Float.NEGATIVE_INFINITY,
            (a, b) -> a > b ? a : b);
    }

    @Override
    public IFloatTensor min(int dim, boolean keepdim) {
        if (dim < 0) dim += rank();
        return reduceDim(dim, keepdim, Float.POSITIVE_INFINITY,
            (a, b) -> a < b ? a : b);
    }

    @Override
    public IFloatTensor prod(int dim, boolean keepdim) {
        if (dim < 0) dim += rank();
        return reduceDim(dim, keepdim, 1.0f, (a, b) -> a * b);
    }

    private IFloatTensor reduceDim(int dim, boolean keepdim,
                                     float init, FloatBinaryOp reducer) {
        int outer = 1;
        for (int i = 0; i < dim; i++) outer *= dim(i);
        int reduce = dim(dim);
        int inner = 1;
        for (int i = dim + 1; i < rank(); i++) inner *= dim(i);

        int[] newShape;
        if (keepdim) {
            newShape = shape().clone();
            newShape[dim] = 1;
        } else {
            newShape = new int[rank() - 1];
            int idx = 0;
            for (int i = 0; i < rank(); i++) {
                if (i != dim) newShape[idx++] = dim(i);
            }
        }
        float[] result = new float[Math.toIntExact(computeSize(newShape))];
        Arrays.fill(result, init);

        // Iterate OUTPUT in C-order to match result[] layout
        int resultLen = result.length;
        for (int k = 0; k < resultLen; k++) {
            int[] outPos = flatToIndex(k, newShape);
            int oIdx = 0;
            for (int j = 0; j < dim; j++) oIdx = oIdx * dim(j) + outPos[j];
            // Compute iIdx: flat index into inner dims (C-order).
            // innerStart maps output position to input dim: keepdim skips the size-1 slot at outPos[dim].
            // Multipliers are C-order strides of inner dims at input positions dim+1..rank-1.
            int innerStart = keepdim ? dim + 1 : dim;
            int innerCount = rank() - (dim + 1);
            int[] mult = new int[innerCount];
            int s = 1;
            for (int p = innerCount - 1; p >= 0; p--) {
                mult[p] = s;
                s = s * dim(dim + 1 + p);
            }
            int iIdx = 0;
            for (int p = 0; p < innerCount; p++) {
                int srcIdx = innerStart + p;
                iIdx = iIdx + mult[p] * outPos[srcIdx];
            }
            if (dim == rank() - 1 && !keepdim) {
                iIdx = outPos[dim - 1];
            }
            float val = init;
            for (int r = 0; r < reduce; r++) {
                val = reducer.apply(val, getStrided(oIdx, dim, r, iIdx));
            }
            result[k] = val;
        }
        return new RereFloatTensor(result, newShape);
    }

    /** Convert flat C-order index to multi-dimensional coordinates */
    private int[] flatToIndex(int flat, int[] shape) {
        int[] idx = new int[shape.length];
        int rem = flat;
        for (int j = shape.length - 1; j >= 0; j--) {
            idx[j] = rem % shape[j];
            rem /= shape[j];
        }
        return idx;
    }

    /** 使用 stride 获取元素（o=outer index, dim=target, r=reduce index, i=inner index） */
    private float getStrided(int o, int dim, int r, int i) {
        long off = offset;
        // Decompose flat outer index o: idx_j = (o / prod(dim[0..j-1])) % dim(j)
        // Key: save the mod result BEFORE dividing, so each dim uses the unscaled index.
        int rem = o;
        for (int j = dim - 1; j >= 0; j--) {
            int idx = rem % dim(j);
            off += (long) idx * strides[j];
            rem /= dim(j);
        }
        off += r * (long) strides[dim];
        // Decompose flat inner index i: idx_j = (i / prod(dim[j+1..])) % dim(j)
        int iRem = i;
        for (int j = rank() - 1; j > dim; j--) {
            int idx = iRem % dim(j);
            off += (long) idx * strides[j];
            iRem /= dim(j);
        }
        return data[(int) off];
    }

    private long flatIndexKeepdim(int o, int dim, int i, int[] shape) {
        // Pre-compute mixed-radix decomposition of o for dimensions 0..dim-1
        int[] outerVals = new int[dim];
        int tmp = o;
        for (int j = dim - 1; j >= 0; j--) {
            outerVals[j] = tmp % dim(j);
            tmp /= dim(j);
        }
        long idx = 0;
        int stride = 1;
        for (int j = shape.length - 1; j >= 0; j--) {
            int v;
            if (j == dim) {
                v = 0;
            } else if (j < dim) {
                v = outerVals[j];
            } else {
                v = i % dim(j);
                i /= dim(j);
            }
            idx += v * stride;
            stride *= shape[j];
        }
        return idx;
    }

    private long flatIndexReduce(int o, int dim, int i, int[] shape) {
        // Pre-compute mixed-radix decomposition of o for outer dims
        int[] outerVals = new int[dim];
        int tmp = o;
        for (int j = dim - 1; j >= 0; j--) {
            outerVals[j] = tmp % dim(j);
            tmp /= dim(j);
        }
        long idx = 0;
        int stride = 1;
        for (int j = shape.length - 1; j >= 0; j--) {
            int actualDim = (j < dim) ? j : j + 1;
            int v;
            if (actualDim < dim) {
                v = outerVals[actualDim];
            } else {
                v = i % dim(actualDim);
                i /= dim(actualDim);
            }
            idx += v * stride;
            stride *= shape[j];
        }
        return idx;
    }

    @Override
    public float sumAll() {
        return reduceAll(0.0f, Float::sum);
    }

    @Override
    public float meanAll() { return sumAll() / totalSize(); }

    @Override
    public float maxAll() {
        return reduceAll(Float.NEGATIVE_INFINITY, Math::max);
    }

    @Override
    public float minAll() {
        return reduceAll(Float.POSITIVE_INFINITY, Math::min);
    }

    @Override
    public float prodAll() { return reduceAll(1.0f, (a, b) -> a * b); }

    private float reduceAll(float init, FloatBinaryOp op) {
        int n = (int) totalSize();
        float result = init;
        for (int i = 0; i < n; i++) {
            result = op.apply(result, linearGet(i));
        }
        return result;
    }

    @Override
    public IFloatTensor argmax(int dim) {
        // argmax returns indices as float tensor
        if (dim < 0) dim += rank();
        int[] newShape;
        if (rank() == 1) {
            newShape = new int[]{1};
        } else {
            newShape = new int[rank() - 1];
            int idx = 0;
            for (int i = 0; i < rank(); i++) {
                if (i != dim) newShape[idx++] = dim(i);
            }
        }
        float[] result = new float[Math.toIntExact(computeSize(newShape))];
        int outer = 1;
        for (int i = 0; i < dim; i++) outer *= dim(i);
        int reduce = dim(dim);
        int inner = 1;
        for (int i = dim + 1; i < rank(); i++) inner *= dim(i);

        for (int o = 0; o < outer; o++) {
            for (int i = 0; i < inner; i++) {
                float maxVal = Float.NEGATIVE_INFINITY;
                int maxIdx = 0;
                for (int r = 0; r < reduce; r++) {
                    float v = getStrided(o, dim, r, i);
                    if (v > maxVal) {
                        maxVal = v;
                        maxIdx = r;
                    }
                }
                long linear = rank() == 1 ? 0 :
                    flatIndexReduce(o, dim, i, newShape);
                result[(int) linear] = maxIdx;
            }
        }
        return new RereFloatTensor(result, newShape);
    }

    @Override
    public IFloatTensor argmin(int dim) {
        if (dim < 0) dim += rank();
        int[] newShape;
        if (rank() == 1) {
            newShape = new int[]{1};
        } else {
            newShape = new int[rank() - 1];
            int idx = 0;
            for (int i = 0; i < rank(); i++) {
                if (i != dim) newShape[idx++] = dim(i);
            }
        }
        float[] result = new float[Math.toIntExact(computeSize(newShape))];
        int outer = 1;
        for (int i = 0; i < dim; i++) outer *= dim(i);
        int reduce = dim(dim);
        int inner = 1;
        for (int i = dim + 1; i < rank(); i++) inner *= dim(i);

        for (int o = 0; o < outer; o++) {
            for (int i = 0; i < inner; i++) {
                float minVal = Float.POSITIVE_INFINITY;
                int minIdx = 0;
                for (int r = 0; r < reduce; r++) {
                    float v = getStrided(o, dim, r, i);
                    if (v < minVal) {
                        minVal = v;
                        minIdx = r;
                    }
                }
                long linear = rank() == 1 ? 0 :
                    flatIndexReduce(o, dim, i, newShape);
                result[(int) linear] = minIdx;
            }
        }
        return new RereFloatTensor(result, newShape);
    }

    @Override
    public IFloatTensor cumsum(int dim) {
        // cumulative sum along dim
        int[] resultShape = shape();
        float[] result = new float[Math.toIntExact(totalSize())];
        int n = dim(dim);
        int outer = 1;
        for (int i = 0; i < dim; i++) outer *= dim(i);
        int inner = 1;
        for (int i = dim + 1; i < rank(); i++) inner *= dim(i);

        for (int o = 0; o < outer; o++) {
            for (int i = 0; i < inner; i++) {
                float cum = 0;
                for (int r = 0; r < n; r++) {
                    cum += getStrided(o, dim, r, i);
                    int[] outIdx = mixedIndex(o, dim, r, i, resultShape);
                    long linear = linearIndex(outIdx, resultShape);
                    result[(int) linear] = cum;
                }
            }
        }
        return new RereFloatTensor(result, resultShape);
    }

    @Override
    public IFloatTensor cumprod(int dim) {
        int[] resultShape = shape();
        float[] result = new float[Math.toIntExact(totalSize())];
        int n = dim(dim);
        int outer = 1;
        for (int i = 0; i < dim; i++) outer *= dim(i);
        int inner = 1;
        for (int i = dim + 1; i < rank(); i++) inner *= dim(i);

        for (int o = 0; o < outer; o++) {
            for (int i = 0; i < inner; i++) {
                float cum = 1;
                for (int r = 0; r < n; r++) {
                    cum *= getStrided(o, dim, r, i);
                    int[] outIdx = mixedIndex(o, dim, r, i, resultShape);
                    long linear = linearIndex(outIdx, resultShape);
                    result[(int) linear] = cum;
                }
            }
        }
        return new RereFloatTensor(result, resultShape);
    }

    @Override
    public IFloatTensor std(int dim, boolean keepdim) {
        IFloatTensor m = mean(dim, keepdim);
        int n = dim(dim);
        // broadcast meanDiff back, compute variance
        IFloatTensor centered = sub(m);
        IFloatTensor sq = centered.pow(2);
        IFloatTensor var = sq.sum(dim, keepdim).div(n - 1); // unbiased
        return var.sqrt();
    }

    @Override
    public IFloatTensor var(int dim, boolean keepdim) {
        IFloatTensor m = mean(dim, keepdim);
        int n = dim(dim);
        IFloatTensor centered = sub(m);
        IFloatTensor sq = centered.pow(2);
        return sq.sum(dim, keepdim).div(n - 1);
    }

    // ==================== Softmax / LogSoftmax ====================

    @Override
    public IFloatTensor softmax(int dim) {
        if (dim < 0) dim += rank();
        IFloatTensor maxVals = max(dim, true);
        IFloatTensor shifted = sub(maxVals);
        IFloatTensor exps = shifted.exp();
        IFloatTensor sumExps = exps.sum(dim, true);
        return exps.div(sumExps);
    }

    @Override
    public IFloatTensor logSoftmax(int dim) {
        if (dim < 0) dim += rank();
        IFloatTensor maxVals = max(dim, true);
        IFloatTensor shifted = sub(maxVals);
        IFloatTensor exps = shifted.exp();
        IFloatTensor sumExps = exps.sum(dim, true);
        return shifted.sub(sumExps.log());
    }

    // ==================== 线性代数 ====================

    @Override
    public IFloatTensor mmul(IFloatTensor other) {
        if (rank() != 2 || other.rank() != 2) {
            throw new UnsupportedOperationException("mmul only supports 2D tensors, use bmm for batched");
        }
        int m = dim(0), k = dim(1), n = other.dim(1);
        if (dim(1) != other.dim(0)) {
            throw new IllegalArgumentException("mmul: " + dim(0) + "x" + dim(1)
                + " @ " + other.dim(0) + "x" + other.dim(1) + " incompatible");
        }
        // Avoid toContiguousFlat() clone for already-contiguous tensors — share the
        // internal array directly. FloatFlatGemm only reads a,b (never mutates).
        float[] aFlat = (isContiguous() && offset == 0 && data.length == totalSize())
            ? data : toContiguousFlat();
        RereFloatTensor rt = asRereFloatTensor(other);
        float[] bFlat = (rt.isContiguous() && rt.offset == 0 && rt.data.length == rt.totalSize())
            ? rt.data : rt.toContiguousFlat();
        float[] result = FloatFlatGemm.flatMmul(aFlat, m, k, bFlat, n);
        return new RereFloatTensor(result, m, n);
    }

    @Override
    public IFloatTensor bmm(IFloatTensor other) {
        int r = rank();
        int or = other.rank();
        if (r < 2 || or < 2) {
            throw new IllegalArgumentException("bmm requires rank >= 2 for both tensors");
        }
        int batchRank = Math.max(r, or) - 2;
        // 对齐 batch dims
        int[] thisShape = shape();
        int[] otherShape = other.shape();
        int[] batchShape = new int[batchRank];
        for (int i = 0; i < batchRank; i++) {
            int thisDim = i < r - 2 ? thisShape[i] : 1;
            int otherDim = i < or - 2 ? otherShape[i] : 1;
            if (thisDim != otherDim && thisDim != 1 && otherDim != 1) {
                throw new IllegalArgumentException("bmm batch dims incompatible: " + Arrays.toString(thisShape)
                    + " @ " + Arrays.toString(otherShape));
            }
            batchShape[i] = Math.max(thisDim, otherDim);
        }
        int m = dim(-2);
        int k = dim(-1);
        int n = other.dim(-1);
        if (k != other.dim(-2)) {
            throw new IllegalArgumentException("bmm: " + m + "x" + k + " @ " + other.dim(-2) + "x" + n + " incompatible");
        }

        // Flat batch iteration
        long batchTotal = 1;
        for (int bd : batchShape) batchTotal *= bd;
        float[] result = new float[Math.toIntExact(batchTotal * m * n)];

        RereFloatTensor otherRt = asRereFloatTensor(other);
        boolean bothContig = isContiguous() && otherRt.isContiguous()
            && offset == 0 && otherRt.offset == 0;
        if (bothContig && batchTotal > 0) {
            // Share internal arrays (no clone) — FloatFlatGemm.flatMmul only reads a,b.
            float[] aFull = data;
            float[] bFull = otherRt.data;
            for (long b = 0; b < batchTotal; b++) {
                long aOffL = b * m * k;
                long bOffL = b * k * n;
                long cOffL = b * m * n;
                if (aOffL > Integer.MAX_VALUE || bOffL > Integer.MAX_VALUE || cOffL > Integer.MAX_VALUE) {
                    throw new IllegalArgumentException("Batch offset exceeds integer range at batch " + b);
                }
                int aOff = (int) aOffL;
                int bOff = (int) bOffL;
                int cOff = (int) cOffL;
                float[] cSlice = FloatFlatGemm.flatMmul(aFull, aOff, m, k, bFull, bOff, n);
                System.arraycopy(cSlice, 0, result, cOff, m * n);
            }
        } else {
            for (long b = 0; b < batchTotal; b++) {
                int off = (int) (b * m * n);
                for (int i = 0; i < m; i++) {
                    for (int j = 0; j < n; j++) {
                        float sum = 0;
                        for (int t = 0; t < k; t++) {
                            sum += getWithBatch(b, batchShape, i, t) * otherRt.getWithBatch(b, batchShape, t, j);
                        }
                        result[off + i * n + j] = sum;
                    }
                }
            }
        }

        int[] resultShape = new int[batchRank + 2];
        for (int i = 0; i < batchRank; i++) resultShape[i] = batchShape[i];
        resultShape[batchRank] = m;
        resultShape[batchRank + 1] = n;
        return new RereFloatTensor(result, resultShape);
    }

    private float getWithBatch(long batchFlat, int[] batchShape, int dim0Idx, int dim1Idx) {
        long off = offset;
        // batch dims
        long remaining = batchFlat;
        for (int j = batchShape.length - 1; j >= 0; j--) {
            long idx = remaining % batchShape[j];
            remaining /= batchShape[j];
            int thisBatchDim = j < rank() - 2 ? dim(j) : 1;
            off += (idx % thisBatchDim) * (long) strides[j];
        }
        // last 2 dims
        int r = rank();
        off += dim0Idx * (long) strides[r - 2];
        off += dim1Idx * (long) strides[r - 1];
        return data[(int) off];
    }

    @Override
    public IFloatTensor einsum(String subscript, IFloatTensor... others) {
        int[][] shapes;
        if (others.length == 0) {
            shapes = new int[][]{shape()};
        } else {
            shapes = new int[others.length + 1][];
            shapes[0] = shape();
            for (int i = 0; i < others.length; i++) shapes[i + 1] = others[i].shape();
        }
        EinsumParser.EinsumSpec spec = EinsumParser.parse(subscript, shapes);

        if (spec.singleInput()) {
            return einsumSingle(spec);
        }
        if (others.length > 1) {
            throw new UnsupportedOperationException(
                "einsum with >2 inputs not yet supported: " + subscript);
        }

        if (spec.contractAxes.isEmpty()) {
            return mul(others[0]);
        }

        // Empty (scalar) 2-input output (e.g. "ij,jk->"): rewrite to keep non-shared
        // labels as output (shared label contracts via matmul), then sum. Reject if
        // no axis is shared between the two inputs.
        if (spec.outputLabels.isEmpty()) {
            java.util.Set<Character> shared = new java.util.HashSet<>(spec.perInputAxes.get(0));
            shared.retainAll(spec.perInputAxes.get(1));
            if (shared.isEmpty()) {
                throw new UnsupportedOperationException(
                    "einsum with 2 inputs, empty output, and no shared contract axis is not supported: "
                    + subscript);
            }
            StringBuilder kept = new StringBuilder();
            for (char c : spec.inputLabels[0].toCharArray()) {
                if (spec.batchAxes.contains(c)) kept.append(c);
            }
            for (char c : spec.inputLabels[0].toCharArray()) {
                if (!spec.batchAxes.contains(c) && !shared.contains(c)
                        && kept.indexOf(String.valueOf(c)) < 0) kept.append(c);
            }
            for (char c : spec.inputLabels[1].toCharArray()) {
                if (!spec.batchAxes.contains(c) && !shared.contains(c)
                        && kept.indexOf(String.valueOf(c)) < 0) kept.append(c);
            }
            if (kept.length() == 0) {
                throw new UnsupportedOperationException(
                    "einsum 2-input scalar reduction has no non-shared labels to keep: " + subscript);
            }
            String fullSub = spec.inputLabels[0] + "," + spec.inputLabels[1] + "->" + kept;
            IFloatTensor full = einsum(fullSub, others[0]);
            return new RereFloatTensor(new float[]{full.sumAll()}, new int[]{1});
        }

        // Per-slice batch loop using FloatFlatGemm for forward.
        // bmm with reshape3D [batch,contract,kept] fails because contract must match
        // between inputs but kept dims differ (e.g. 2 vs 4 for "ij,jk->ik").
        int B = 1, keptA = 1, K = 1;
        for (char c : spec.inputLabels[0].toCharArray()) {
            if (spec.batchAxes.contains(c)) B *= spec.axisSizes.get(c);
            else if (spec.contractAxes.contains(c)) { /* skip */ }
            else keptA *= spec.axisSizes.get(c);
        }
        for (char c : spec.inputLabels[1].toCharArray()) {
            if (spec.batchAxes.contains(c)) { /* already counted */ }
            else if (spec.contractAxes.contains(c)) { /* skip */ }
            else K *= spec.axisSizes.get(c);
        }
        int contractSize = 1;
        for (char c : spec.contractAxes) {
            contractSize *= spec.axisSizes.get(c);
        }

        float[] aData = toFloatArray();
        float[] bData = others[0].toFloatArray();

        int outTotal = B * keptA * K;
        float[] outData = new float[outTotal];

        for (int bi = 0; bi < B * keptA; bi++) {
            int bj = B > 1 ? bi / keptA : 0;
            float[] aSlice = java.util.Arrays.copyOfRange(aData, bi * contractSize, (bi + 1) * contractSize);
            float[] bSlice = java.util.Arrays.copyOfRange(bData, bj * contractSize * K, (bj + 1) * contractSize * K);
            float[] cSlice = com.yishape.lab.math.compute.FloatFlatGemm.flatMmul(
                aSlice, 0, 1, contractSize, bSlice, 0, K);
            System.arraycopy(cSlice, 0, outData, bi * K, K);
        }

        return new RereFloatTensor(outData, spec.outputShape(shape(), others[0].shape()));
    }

    private IFloatTensor einsumSingle(EinsumParser.EinsumSpec spec) {
        // Repeated labels within one input → diagonal/trace ("ii->i", "ii->").
        java.util.List<int[]> reps = EinsumParser.repeatedLabelPairs(spec.inputLabels[0]);
        if (!reps.isEmpty()) {
            return einsumDiagonal(spec, reps);
        }
        if (!spec.contractAxes.isEmpty()) {
            // Empty (scalar) output: sum ALL elements → rank-1 [1].
            if (spec.outputLabels.isEmpty()) {
                return new RereFloatTensor(new float[]{sumAll()}, new int[]{1});
            }
            IFloatTensor result = this;
            int[] sortedDims = spec.contractAxes.stream()
                .mapToInt(c -> spec.inputLabels[0].indexOf(c))
                .sorted().toArray();
            for (int i = sortedDims.length - 1; i >= 0; i--) {
                boolean keep = spec.outputLabels.indexOf(spec.inputLabels[0].charAt(sortedDims[i])) >= 0;
                result = result.sum(sortedDims[i], keep);
            }
            return result;
        }
        // Pure permutation
        int[] perm = new int[spec.inputLabels[0].length()];
        for (int i = 0; i < spec.outputLabels.length(); i++) {
            char c = spec.outputLabels.charAt(i);
            perm[i] = spec.inputLabels[0].indexOf(c);
        }
        return permute(perm);
    }

    /**
     * Diagonal/trace einsum for a single input with a repeated label. Supports the
     * common 2D square case {@code "ii->i"} (extract main diagonal → [N]) and
     * {@code "ii->"} (trace → scalar). Mirrors {@link RereDoubleTensor}'s impl.
     */
    private IFloatTensor einsumDiagonal(EinsumParser.EinsumSpec spec, java.util.List<int[]> reps) {
        if (reps.size() != 1 || spec.inputLabels[0].length() != 2) {
            throw new UnsupportedOperationException(
                "einsum repeated-label case only supports 2D diagonal/trace (\"ii->i\" / \"ii->\"), got: \""
                + spec.inputLabels[0] + "->" + spec.outputLabels + "\"");
        }
        char rep = spec.inputLabels[0].charAt(reps.get(0)[0]);
        int[] shape = shape();
        if (shape[0] != shape[1]) {
            throw new IllegalArgumentException(
                "einsum diagonal requires a square matrix, got [" + shape[0] + "," + shape[1] + "]");
        }
        int n = shape[0];
        for (char c : spec.outputLabels.toCharArray()) {
            if (c != rep) {
                throw new UnsupportedOperationException(
                    "einsum diagonal output must be empty (trace) or the repeated label only, got: \""
                    + spec.outputLabels + "\"");
            }
        }
        if (spec.outputLabels.isEmpty()) {
            float tr = 0;
            for (int k = 0; k < n; k++) tr += get(k, k);
            return new RereFloatTensor(new float[]{tr}, new int[]{1});
        }
        float[] diag = new float[n];
        for (int k = 0; k < n; k++) diag[k] = get(k, k);
        return new RereFloatTensor(diag, n);
    }

    // ==================== 高级操作 ====================

    @Override
    public IFloatTensor gather(int dim, IFloatTensor index) {
        if (dim < 0) dim += rank();
        int srcRank = rank();
        int[] srcShape = shape();
        int[] idxShape = index.shape();
        int idxRank = idxShape.length;
        // Output shape: index.shape + source.shape[dim+1:]
        int trailingRank = srcRank - dim - 1;
        int[] resultShape = new int[idxRank + trailingRank];
        System.arraycopy(idxShape, 0, resultShape, 0, idxRank);
        for (int i = 0; i < trailingRank; i++) resultShape[idxRank + i] = srcShape[dim + 1 + i];
        int resultSize = 1;
        for (int d : resultShape) resultSize *= d;
        float[] result = new float[resultSize];
        int[] idxIdx = new int[idxRank];
        for (int i = 0; i < resultSize; i++) {
            int[] outIdx = unlinearize(i, resultShape);
            // Extract only the first idxRank indices for the index tensor lookup
            System.arraycopy(outIdx, 0, idxIdx, 0, idxRank);
            int gatherIdx = (int) index.get(idxIdx);
            // Build source index: outIdx[0..idxRank-1] with gatherIdx at dim
            int[] srcIdx = new int[srcRank];
            for (int j = 0; j < dim; j++) srcIdx[j] = outIdx[j];
            srcIdx[dim] = gatherIdx;
            for (int j = 0; j < trailingRank; j++) srcIdx[dim + 1 + j] = outIdx[idxRank + j];
            result[i] = get(srcIdx);
        }
        return new RereFloatTensor(result, resultShape);
    }

    @Override
    public IFloatTensor scatter(int dim, IFloatTensor index, IFloatTensor source) {
        if (dim < 0) dim += rank();
        float[] result = toFloatArray();
        int[] resultShape = shape();
        for (long i = 0; i < index.totalSize(); i++) {
            int[] idx = unlinearize(i, index.shape());
            int[] tgtIdx = new int[rank()];
            for (int j = 0; j < rank(); j++) {
                tgtIdx[j] = j == dim ? (int) index.get(idx) : idx[j];
            }
            long linear = linearIndex(tgtIdx, resultShape);
            result[(int) linear] = source.get(idx);
        }
        return new RereFloatTensor(result, resultShape);
    }

    @Override
    public IFloatTensor scatterAdd(int dim, IFloatTensor index, IFloatTensor source) {
        if (dim < 0) dim += rank();
        float[] result = toFloatArray();
        int[] resultShape = shape();
        for (long i = 0; i < index.totalSize(); i++) {
            int[] idx = unlinearize(i, index.shape());
            int[] tgtIdx = new int[rank()];
            for (int j = 0; j < rank(); j++) {
                tgtIdx[j] = j == dim ? (int) index.get(idx) : idx[j];
            }
            long linear = linearIndex(tgtIdx, resultShape);
            result[(int) linear] += source.get(idx);
        }
        return new RereFloatTensor(result, resultShape);
    }

    @Override
    public IFloatTensor where(IFloatTensor condition, IFloatTensor other) {
        int[] resultShape = TensorShape.broadcastShape(
            shape(), TensorShape.broadcastShape(other.shape(), condition.shape()));
        float[] result = new float[Math.toIntExact(computeSize(resultShape))];
        for (long i = 0; i < result.length; i++) {
            int[] idx = unlinearize(i, resultShape);
            float condVal = getWithBroadcast(idx, condition);
            result[(int) i] = condVal > 0.5 ?
                getWithBroadcast(idx, this) : getWithBroadcast(idx, other);
        }
        return new RereFloatTensor(result, resultShape);
    }

    @Override
    public IFloatTensor topk(int k, int dim, boolean largest) {
        if (dim < 0) dim += rank();
        int n = dim(dim);
        int[] resultShape = shape().clone();
        resultShape[dim] = k;
        float[] values = new float[Math.toIntExact(computeSize(resultShape))];
        float[] indices = new float[Math.toIntExact(computeSize(resultShape))];
        int outer = 1;
        for (int i = 0; i < dim; i++) outer *= dim(i);
        int inner = 1;
        for (int i = dim + 1; i < rank(); i++) inner *= dim(i);
        for (int o = 0; o < outer; o++) {
            for (int i = 0; i < inner; i++) {
                // collect all values along dim
                float[] vals = new float[n];
                for (int r = 0; r < n; r++) {
                    vals[r] = getStrided(o, dim, r, i);
                }
                // argsort
                Integer[] idxs = new Integer[n];
                for (int r = 0; r < n; r++) idxs[r] = r;
                Arrays.sort(idxs, (a, b) -> largest ?
                    Float.compare(vals[b], vals[a]) : Float.compare(vals[a], vals[b]));
                // write top k
                for (int r = 0; r < k; r++) {
                    int[] outIdx;
                    if (rank() == 1) {
                        outIdx = new int[]{r};
                    } else {
                        outIdx = new int[rank()];
                        int tmp = o;
                        for (int j = dim - 1; j >= 0; j--) {
                            outIdx[j] = tmp % dim(j);
                            tmp /= dim(j);
                        }
                        outIdx[dim] = r;
                        tmp = i;
                        for (int j = rank() - 1; j > dim; j--) {
                            outIdx[j] = tmp % dim(j);
                            tmp /= dim(j);
                        }
                    }
                    long linear = linearIndex(outIdx, resultShape);
                    values[(int) linear] = vals[idxs[r]];
                    indices[(int) linear] = idxs[r];
                }
            }
        }
        // Return values only (user can use topk with indices via separate call)
        return new RereFloatTensor(values, resultShape);
    }

    @Override
    public IFloatTensor pad(int[][] padding, String mode, float value) {
        if (padding.length != rank()) {
            throw new IllegalArgumentException("padding length must match rank");
        }
        int[] newShape = new int[rank()];
        for (int i = 0; i < rank(); i++) {
            newShape[i] = dim(i) + padding[i][0] + padding[i][1];
        }
        long total = 1;
        for (int d : newShape) total *= d;
        float[] result = new float[Math.toIntExact(total)];
        if (!"constant".equals(mode)) {
            throw new UnsupportedOperationException("pad mode not implemented: " + mode);
        }
        // Fill with pad value
        Arrays.fill(result, value);
        // Copy original data
        for (long i = 0; i < totalSize(); i++) {
            int[] srcIdx = unlinearize((int) i, shape());
            int[] tgtIdx = new int[rank()];
            boolean valid = true;
            for (int j = 0; j < rank(); j++) {
                tgtIdx[j] = srcIdx[j] + padding[j][0];
                if (tgtIdx[j] < 0 || tgtIdx[j] >= newShape[j]) valid = false;
            }
            if (valid) {
                long linear = linearIndex(tgtIdx, newShape);
                result[(int) linear] = get(srcIdx);
            }
        }
        return new RereFloatTensor(result, newShape);
    }

    @Override
    public IFloatTensor indexSelect(int dim, IFloatTensor index) {
        return gather(dim, index);
    }

    @Override
    public IFloatTensor argsort(int dim, boolean descending) {
        int d = dim < 0 ? dim + rank() : dim;
        int[] s = shape();
        int dimSize = s[d];
        int outerTotal = 1;
        for (int i = 0; i < d; i++) outerTotal *= s[i];
        int innerTotal = 1;
        for (int i = d + 1; i < rank(); i++) innerTotal *= s[i];

        float[] inData = toFloatArray();
        float[] outData = new float[inData.length];

        for (int outer = 0; outer < outerTotal; outer++) {
            for (int inner = 0; inner < innerTotal; inner++) {
                int baseStride = outer * dimSize * innerTotal + inner;
                int[] origIdx = new int[dimSize];
                float[] sliceVals = new float[dimSize];
                for (int i = 0; i < dimSize; i++) {
                    origIdx[i] = i;
                    sliceVals[i] = inData[baseStride + i * innerTotal];
                }
                for (int i = 1; i < dimSize; i++) {
                    int ki = origIdx[i];
                    float kv = sliceVals[i];
                    int j = i - 1;
                    while (j >= 0 && (descending ? sliceVals[j] < kv : sliceVals[j] > kv)) {
                        origIdx[j + 1] = origIdx[j];
                        sliceVals[j + 1] = sliceVals[j];
                        j--;
                    }
                    origIdx[j + 1] = ki;
                    sliceVals[j + 1] = kv;
                }
                for (int i = 0; i < dimSize; i++) {
                    outData[baseStride + i * innerTotal] = origIdx[i];
                }
            }
        }
        return new RereFloatTensor(outData, s);
    }

    @Override
    public IFloatTensor tril(int diagonal) {
        int r = rank();
        if (r < 2) return (IFloatTensor) clone();
        int M = dim(r - 2);
        int N = dim(r - 1);
        float[] result = toFloatArray();
        int batchStride = M * N;
        int batchCount = result.length / batchStride;
        for (int b = 0; b < batchCount; b++) {
            int base = b * batchStride;
            for (int i = 0; i < M; i++) {
                for (int j = 0; j < N; j++) {
                    if (j > i + diagonal) {
                        result[base + i * N + j] = 0.0f;
                    }
                }
            }
        }
        return new RereFloatTensor(result, shape());
    }

    @Override
    public IFloatTensor unfold(int dim, int size, int stride, int dilation) {
        if (dim < 0) dim += rank();
        int n = dim(dim);
        int outSize = (n - dilation * (size - 1) - 1) / stride + 1;
        int[] resultShape = new int[rank() + 1];
        for (int i = 0; i < rank(); i++) {
            resultShape[i] = i == dim ? outSize : dim(i);
        }
        resultShape[rank()] = size;
        long total = 1;
        for (int d : resultShape) total *= d;
        float[] result = new float[Math.toIntExact(total)];
        for (long i = 0; i < result.length; i++) {
            int[] idx = unlinearize((int) i, resultShape);
            int[] srcIdx = new int[rank()];
            for (int j = 0; j < rank(); j++) {
                if (j == dim) {
                    srcIdx[j] = idx[j] * stride + idx[rank()] * dilation;
                } else {
                    srcIdx[j] = idx[j];
                }
            }
            // Bounds check: return 0 for out-of-range positions
            boolean outOfBounds = false;
            for (int j = 0; j < rank(); j++) {
                if (srcIdx[j] < 0 || srcIdx[j] >= dim(j)) {
                    outOfBounds = true;
                    break;
                }
            }
            result[(int) i] = outOfBounds ? 0.0f : get(srcIdx);
        }
        return new RereFloatTensor(result, resultShape);
    }

    @Override
    public IFloatTensor nonzero() {
        java.util.ArrayList<Long> positions = new java.util.ArrayList<>();
        int n = (int) totalSize();
        for (int i = 0; i < n; i++) {
            if (linearGet(i) != 0) {
                positions.add((long) i);
            }
        }
        float[] result = new float[positions.size() * rank()];
        int idx = 0;
        for (long pos : positions) {
            int[] indices = unlinearize((int) pos, shape());
            for (int j = 0; j < rank(); j++) {
                result[idx++] = indices[j];
            }
        }
        return new RereFloatTensor(result, positions.size(), rank());
    }

    @Override
    public IFloatTensor maskedSelect(IFloatTensor mask) {
        java.util.ArrayList<Float> selected = new java.util.ArrayList<>();
        for (int i = 0; i < (int) totalSize(); i++) {
            int[] idx = unlinearize(i, shape());
            if (mask.get(idx) > 0.5) {
                selected.add(linearGet(i));
            }
        }
        float[] result = new float[selected.size()];
        for (int i = 0; i < selected.size(); i++) result[i] = selected.get(i);
        return new RereFloatTensor(result, result.length);
    }

    @Override
    public IFloatTensor maskedFill(IFloatTensor mask, float value) {
        float[] result = toFloatArray();
        for (int i = 0; i < (int) totalSize(); i++) {
            int[] idx = unlinearize(i, shape());
            if (mask.get(idx) > 0.5) {
                result[i] = value;
            }
        }
        return new RereFloatTensor(result, shape());
    }

    @Override
    public IFloatTensor cat(int dim, IFloatTensor... others) {
        if (dim < 0) dim += rank();
        int totalDim = dim(dim);
        for (IFloatTensor t : others) totalDim += t.dim(dim);
        int[] newShape = shape().clone();
        newShape[dim] = totalDim;
        float[] result = new float[Math.toIntExact(computeSize(newShape))];
        // Copy this tensor
        copyInto(result, this, newShape, 0, dim);
        int offset = dim(dim);
        for (IFloatTensor t : others) {
            copyInto(result, t, newShape, offset, dim);
            offset += t.dim(dim);
        }
        return new RereFloatTensor(result, newShape);
    }

    private void copyInto(float[] target, IFloatTensor src, int[] targetShape,
                           int dimOffset, int dim) {
        // Fast path: RereFloatTensor has O(1) linearGet
        // Fallback: extract data once to avoid per-element toFloatArray() copies
        float[] srcData = (src instanceof RereFloatTensor rt) ? null : src.toFloatArray();
        for (long i = 0; i < src.totalSize(); i++) {
            int[] srcIdx = unlinearize((int) i, src.shape());
            int[] tgtIdx = new int[targetShape.length];
            for (int j = 0; j < targetShape.length; j++) {
                tgtIdx[j] = j == dim ? srcIdx[j] + dimOffset : srcIdx[j];
            }
            long linear = linearIndex(tgtIdx, targetShape);
            target[(int) linear] = (srcData != null) ? srcData[(int) i]
                : ((RereFloatTensor) src).linearGet(i);
        }
    }

    @Override
    public IFloatTensor stack(int dim, IFloatTensor... tensors) {
        if (dim < 0) dim = rank() + 1;
        int[] elemShape = shape();
        for (IFloatTensor t : tensors) {
            if (!Arrays.equals(t.shape(), elemShape)) {
                throw new IllegalArgumentException("stack: all tensors must have same shape");
            }
        }
        int[] newShape = new int[rank() + 1];
        for (int i = 0; i < dim; i++) newShape[i] = elemShape[i];
        newShape[dim] = 1 + tensors.length;
        for (int i = dim + 1; i < newShape.length; i++) {
            newShape[i] = elemShape[i - 1];
        }
        // Concatenate along new axis by first unsqueezing each, then cat
        IFloatTensor[] all = new IFloatTensor[1 + tensors.length];
        all[0] = unsqueeze(dim);
        for (int i = 0; i < tensors.length; i++) {
            all[i + 1] = tensors[i].unsqueeze(dim);
        }
        return all[0].cat(dim, java.util.Arrays.copyOfRange(all, 1, all.length));
    }

    @Override
    public List<IFloatTensor> unstack(int dim) {
        if (dim < 0) dim += rank();
        int n = dim(dim);
        List<IFloatTensor> result = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            result.add(select(dim, i));
        }
        return result;
    }

    @Override
    public IFloatTensor normalize(float p, int dim) {
        if (dim < 0) dim += rank();
        IFloatTensor norm = abs().pow(p).sum(dim, true).pow(1.0f / p);
        return div(norm);
    }

    // ==================== 就地操作 ====================

    @Override
    public IFloatTensor add_(IFloatTensor other) {
        int n = (int) totalSize();
        RereFloatTensor o = asRereFloatTensor(other);
        for (int i = 0; i < n; i++) {
            linearSet(i, linearGet(i) + o.linearGet(i));
        }
        return this;
    }

    @Override
    public IFloatTensor sub_(IFloatTensor other) {
        int n = (int) totalSize();
        RereFloatTensor o = asRereFloatTensor(other);
        for (int i = 0; i < n; i++) {
            linearSet(i, linearGet(i) - o.linearGet(i));
        }
        return this;
    }

    @Override
    public IFloatTensor mul_(IFloatTensor other) {
        int n = (int) totalSize();
        RereFloatTensor o = asRereFloatTensor(other);
        for (int i = 0; i < n; i++) {
            linearSet(i, linearGet(i) * o.linearGet(i));
        }
        return this;
    }

    @Override
    public IFloatTensor div_(IFloatTensor other) {
        int n = (int) totalSize();
        RereFloatTensor o = asRereFloatTensor(other);
        for (int i = 0; i < n; i++) {
            linearSet(i, linearGet(i) / o.linearGet(i));
        }
        return this;
    }

    @Override
    public IFloatTensor fill_(float value) {
        fill(value);
        return this;
    }

    @Override public IFloatTensor neg_() {
        int n = (int) totalSize();
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            for (int i = 0; i < n; i++) data[i] = -data[i];
        } else {
            for (int i = 0; i < n; i++) linearSet(i, -linearGet(i));
        }
        return this;
    }

    @Override public IFloatTensor abs_() {
        int n = (int) totalSize();
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            for (int i = 0; i < n; i++) { if (data[i] < 0) data[i] = -data[i]; }
        } else {
            for (int i = 0; i < n; i++) { float v = linearGet(i); if (v < 0) linearSet(i, -v); }
        }
        return this;
    }

    @Override public IFloatTensor relu_() {
        int n = (int) totalSize();
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            for (int i = 0; i < n; i++) { if (data[i] < 0) data[i] = 0; }
        } else {
            for (int i = 0; i < n; i++) { float v = linearGet(i); if (v < 0) linearSet(i, 0); }
        }
        return this;
    }

    @Override public IFloatTensor sigmoid_() {
        int n = (int) totalSize();
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            for (int i = 0; i < n; i++) data[i] = (float) (1.0 / (1.0 + Math.exp(-data[i])));
        } else {
            for (int i = 0; i < n; i++) {
                linearSet(i, (float) (1.0 / (1.0 + Math.exp(-linearGet(i)))));
            }
        }
        return this;
    }

    @Override public IFloatTensor tanh_() {
        int n = (int) totalSize();
        if (isContiguous() && offset == 0 && data.length == totalSize()) {
            for (int i = 0; i < n; i++) data[i] = (float) Math.tanh(data[i]);
        } else {
            for (int i = 0; i < n; i++) linearSet(i, (float) Math.tanh(linearGet(i)));
        }
        return this;
    }

    @Override
    public IFloatTensor copy_(IFloatTensor src) {
        if (totalSize() != src.totalSize()) {
            throw new IllegalArgumentException("copy_ size mismatch");
        }
        int n = (int) totalSize();
        RereFloatTensor o = asRereFloatTensor(src);
        for (int i = 0; i < n; i++) {
            linearSet(i, o.linearGet(i));
        }
        return this;
    }

    // ==================== 转换桥接 ====================

    @Override
    public IFloatVector toVector() {
        if (isContiguous() && offset == 0 && rank() == 1) {
            return IFloatVector.of(data);
        }
        return IFloatVector.of(toFloatArray());
    }

    @Override
    public IFloatVector toVectorCopy() {
        return IFloatVector.of(toFloatArray());
    }

    @Override
    public IFloatMatrix toMatrix() {
        if (rank() != 2) {
            throw new IllegalStateException("toMatrix requires 2D tensor, got rank " + rank());
        }
        return Linalg.fromArray(toFloatArray(), dim(0), dim(1));
    }

    @Override
    public IDoubleTensor toDoubleTensor() {
        int n = (int) totalSize();
        double[] dData = new double[n];
        float[] fData = toFloatArray();
        for (int i = 0; i < n; i++) dData[i] = fData[i];
        return new RereDoubleTensor(dData, shape());
    }

    @Override
    public IFloatTensor copy() {
        return clone();
    }

    @Override
    public IFloatTensor clone() {
        return new RereFloatTensor(toFloatArray(), shape());
    }

    @Override
    public String toString() {
        if (rank() == 1) {
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < Math.min(dim(0), 20); i++) {
                sb.append(String.format("%.4f", get(i)));
                if (i < dim(0) - 1 && i < 19) sb.append(", ");
            }
            if (dim(0) > 20) sb.append(", ...");
            sb.append("]");
            return sb.toString();
        } else if (rank() == 2) {
            StringBuilder sb = new StringBuilder("[\n");
            for (int i = 0; i < dim(0); i++) {
                sb.append("  [");
                for (int j = 0; j < Math.min(dim(1), 12); j++) {
                    sb.append(String.format("%.4f", get(i, j)));
                    if (j < dim(1) - 1 && j < 11) sb.append(", ");
                }
                if (dim(1) > 12) sb.append(", ...");
                sb.append("]");
                if (i < dim(0) - 1) sb.append(",\n");
            }
            sb.append("\n]");
            return sb.toString();
        } else {
            StringBuilder sb = new StringBuilder("Tensor(");
            sb.append(Arrays.toString(shape()));
            sb.append(") {\n  data: [");
            int show = Math.min((int) totalSize(), 30);
            for (int i = 0; i < show; i++) {
                int[] idx = unlinearize(i, shape());
                sb.append(String.format("%.4f", get(idx)));
                if (i < show - 1) sb.append(", ");
            }
            if (totalSize() > 30) sb.append(", ...");
            sb.append("]\n}");
            return sb.toString();
        }
    }

    // ==================== 内部工具 ====================

    private static long computeSize(int[] shape) {
        long size = 1;
        for (int d : shape) size *= d;
        return size;
    }

    private static void validateShape(long dataLen, int[] shape) {
        long expected = 1;
        for (int d : shape) expected *= d;
        if (expected != dataLen) {
            throw new IllegalArgumentException("Data length " + dataLen + " != shape size " + expected);
        }
    }

    private static int[] unlinearize(long flat, int[] shape) {
        int[] idx = new int[shape.length];
        long remaining = flat;
        for (int j = shape.length - 1; j >= 0; j--) {
            idx[j] = (int) (remaining % shape[j]);
            remaining /= shape[j];
        }
        return idx;
    }

    private static long linearIndex(int[] indices, int[] shape) {
        long idx = 0;
        long stride = 1;
        for (int i = shape.length - 1; i >= 0; i--) {
            idx += indices[i] * stride;
            stride *= shape[i];
        }
        return idx;
    }

    private static int[] mixedIndex(int o, int dim, int r, int i, int[] shape) {
        int[] idx = new int[shape.length];
        int tmp = o;
        for (int j = dim - 1; j >= 0; j--) {
            idx[j] = tmp % shape[j];
            tmp /= shape[j];
        }
        idx[dim] = r;
        tmp = i;
        for (int j = shape.length - 1; j > dim; j--) {
            idx[j] = tmp % shape[j];
            tmp /= shape[j];
        }
        return idx;
    }

    /** 带广播的 get：对每一维取模 source 的对应大小 */
    private static float getWithBroadcast(int[] idx, IFloatTensor tensor) {
        int[] shapedIdx = new int[tensor.rank()];
        int diff = idx.length - tensor.rank();
        for (int i = 0; i < tensor.rank(); i++) {
            int sourceDim = tensor.dim(i);
            shapedIdx[i] = sourceDim == 1 ? 0 : idx[diff + i];
        }
        return tensor.get(shapedIdx);
    }
}
