package com.yishape.lab.math.plot.svg;

import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.PlotAxisScale;

/**
 * 笛卡尔轴线性/对数（底 10）数据↔屏幕坐标映射。
 */
public final class AxisScaleMapping {

    private static final double LOG_EPS = 1e-300;

    private AxisScaleMapping() {
    }

    public static double sanitizePositive(double v) {
        return v <= 0 ? LOG_EPS : v;
    }

    public static double[] padRange(double min, double max, PlotAxisScale scale) {
        if (Double.isNaN(min) || Double.isInfinite(min)) {
            min = 0;
        }
        if (Double.isNaN(max) || Double.isInfinite(max)) {
            max = 1;
        }
        if (scale == PlotAxisScale.LOG) {
            double lo = sanitizePositive(min);
            double hi = sanitizePositive(max);
            if (hi <= lo) {
                hi = lo * 10;
            }
            return new double[]{lo / 1.08, hi * 1.08};
        }
        double margin = (max - min) * 0.1;
        if (margin == 0) {
            margin = Math.abs(min) * 0.1;
        }
        if (margin == 0) {
            margin = 1;
        }
        return new double[]{min - margin, max + margin};
    }

    public static double tickValue(double min, double max, int index, int tickCount, PlotAxisScale scale) {
        if (tickCount <= 0) {
            return min;
        }
        double t = index / (double) tickCount;
        if (scale == PlotAxisScale.LOG) {
            double lo = Math.log10(sanitizePositive(min));
            double hi = Math.log10(sanitizePositive(max));
            return Math.pow(10, lo + t * (hi - lo));
        }
        return min + t * (max - min);
    }

    public static double toScreenX(ChartConfig config, double value, double min, double max, PlotAxisScale scale) {
        double left = config.paddingLeft;
        double width = config.width - config.paddingLeft - config.paddingRight;
        if (width <= 0) {
            return left;
        }
        if (scale == PlotAxisScale.LOG) {
            double lo = Math.log10(sanitizePositive(min));
            double hi = Math.log10(sanitizePositive(max));
            double v = Math.log10(sanitizePositive(value));
            double span = hi - lo;
            double t = span == 0 ? 0.5 : (v - lo) / span;
            return left + t * width;
        }
        double span = max - min;
        if (span == 0) {
            return left + width / 2;
        }
        return left + (value - min) / span * width;
    }

    public static double toScreenY(ChartConfig config, double value, double min, double max, PlotAxisScale scale) {
        double bottom = config.height - config.paddingBottom;
        double height = config.height - config.paddingTop - config.paddingBottom;
        if (height <= 0) {
            return bottom;
        }
        if (scale == PlotAxisScale.LOG) {
            double lo = Math.log10(sanitizePositive(min));
            double hi = Math.log10(sanitizePositive(max));
            double v = Math.log10(sanitizePositive(value));
            double span = hi - lo;
            double t = span == 0 ? 0.5 : (v - lo) / span;
            return bottom - t * height;
        }
        double span = max - min;
        if (span == 0) {
            return bottom - height / 2;
        }
        return bottom - (value - min) / span * height;
    }
}
