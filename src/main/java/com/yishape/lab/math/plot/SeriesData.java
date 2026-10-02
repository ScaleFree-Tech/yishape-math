package com.yishape.lab.math.plot;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import com.yishape.lab.math.linalg.IDoubleVector;
import com.yishape.lab.math.linalg.IFloatVector;
import com.yishape.lab.math.linalg.IVector;

/**
 * Series data value object used by chart renderers.
 * <p>2026-10-02：新增 {@link #xData()}/{@link #yData()} 惰性物化缓存——
 * 渲染热路径曾全程 {@code IVector<Double>.get(i)} 装箱；现首次访问物化为
 * {@code double[]}，后续 range/sort/draw 复用。数据源变更时调用
 * {@link #invalidateCache()}。</p>
 *
 * @author lteb2
 */
public class SeriesData {
    public String name;
    public IVector<Double> x;
    public IVector<Double> y;
    public PlotStyle style;
    public String type;
    /** 0 = primary Y, 1 = secondary (right) axis */
    public int yAxisIndex = 0;
    public List<String> labels;
    public Map<String, Object> extraData;
    /**
     * When true, line segments are sorted by y (then by index) for connecting points;
     * used by jointplot right marginal density (data is x=density, y=original variable).
     */
    public boolean sortLineByY;

    /** 惰性物化的 x/y 平面数据缓存（渲染热路径用） */
    private double[] xDataCache;
    private double[] yDataCache;

    public SeriesData(String name, IVector<Double> x, IVector<Double> y,
                      PlotStyle style, String type) {
        this.name = name;
        this.x = x;
        this.y = y;
        this.style = style;
        this.type = type;
        this.labels = new ArrayList<>();
        this.extraData = new HashMap<>();
    }

    /** x 的 double[] 视图（首次物化后缓存快照）；x==null 返回 null。 */
    public double[] xData() {
        if (xDataCache == null && x != null) {
            double[] src = toDoubleArray(x);
            // clone：getData() 可能返回底层活数组，缓存快照避免渲染期间源被改动
            xDataCache = src == null ? null : src.clone();
        }
        return xDataCache;
    }

    /** y 的 double[] 视图（首次物化后缓存快照）；y==null 返回 null。 */
    public double[] yData() {
        if (yDataCache == null && y != null) {
            double[] src = toDoubleArray(y);
            yDataCache = src == null ? null : src.clone();
        }
        return yDataCache;
    }

    /** 外部改动 x/y 后调用，使缓存失效。 */
    public void invalidateCache() {
        xDataCache = null;
        yDataCache = null;
    }

    public static double[] toDoubleArray(IVector<?> v) {
        if (v == null) {
            return null;
        }
        if (v instanceof IDoubleVector dv) {
            return dv.getData();
        }
        if (v instanceof IFloatVector fv) {
            float[] f = fv.getData();
            double[] d = new double[f.length];
            for (int i = 0; i < f.length; i++) {
                d[i] = f[i];
            }
            return d;
        }
        int n = v.size();
        double[] d = new double[n];
        for (int i = 0; i < n; i++) {
            Object o = v.get(i);
            d[i] = (o instanceof Number num) ? num.doubleValue() : Double.NaN;
        }
        return d;
    }
}
