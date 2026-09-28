package com.yishape.lab.math.vecidx.impl;

import com.yishape.lab.math.vecidx.VecSearchOption;
import com.yishape.lab.math.vecidx.IDisMetric;


import java.io.IOException;
import java.nio.file.Path;

/**
 * 纯 Java HNSW 双精度向量索引，内部委托给 {@link RereHnswFloatVecIdx}。
 */
public final class RereHnswDoubleVecIdx extends AbstractDoubleVecIdx<RereHnswFloatVecIdx>
        {

    private static final long serialVersionUID = 1L;

    public RereHnswDoubleVecIdx(double[][] data, String[] ids,
            IDisMetric<Double> metric, VecSearchOption options) {
        super(validate(data, ids), metric,
                new RereHnswFloatVecIdx(toFloat(data), ids, floatMetric(metric), options));
    }

    /** 内部构造：包装已有的 float 索引。 */
    RereHnswDoubleVecIdx(RereHnswFloatVecIdx inner, IDisMetric<Double> metric) {
        super(inner.dimensions(), metric, inner);
    }

    @Override
    public void save(Path directory) throws IOException {
        inner.save(directory);
    }

    /**
     * 从磁盘加载索引（全内存，支持增量增删）。
     */
    public static RereHnswDoubleVecIdx loadFromDisk(Path directory, IDisMetric<Double> metric) throws IOException {
        IDisMetric<Float> fm = AbstractDoubleVecIdx.floatMetric(metric);
        RereHnswFloatVecIdx inner = RereHnswFloatVecIdx.loadFromDisk(directory, fm);
        return new RereHnswDoubleVecIdx(inner, metric);
    }
}