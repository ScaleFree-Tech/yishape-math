package com.yishape.lab.math.plot.svg;

import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.PlotAxisScale;

/**
 * 笛卡尔轴线性/对数（底 10）数据↔屏幕坐标映射。
 */
public final class AxisScaleMapping {

    private static final double LOG_EPS = 1e-300;
    private static final com.yishape.lab.util.YishapeLogger log =
            com.yishape.lab.util.YishapeLogger.getLogger(AxisScaleMapping.class);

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
        if (scale == PlotAxisScale.TIME) {
            return TimeAxisMapping.padRange(min, max);
        }
        if (scale == PlotAxisScale.LOG) {
            if (min <= 0 || max <= 0) {
                // 非正数据映射到 1e-300 会静默堆在轴边缘——必须留下诊断线索
                log.warn("Log axis requested with non-positive range [{}, {}]; "
                        + "non-positive values collapse to the axis edge", min, max);
            }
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
        // 兼容包装：经 nice-ticks 数组取第 index 个（旧实现为线性/几何插值，标签不友好）
        double[] ts = ticks(min, max, Math.max(2, tickCount + 1), scale);
        if (ts.length == 0) {
            return min;
        }
        int i = Math.max(0, Math.min(index, ts.length - 1));
        return ts[i];
    }

    /**
     * 生成轴刻度值（线性 1-2-5 / 对数十进制），与数据映射使用同一 scale。
     * 2026-10-02：此前 tick 与数据映射分属两套坐标（log 数据 + 线性刻度），
     * 刻度标签与图形错位；现统一从本方法取刻度。
     */
    public static double[] ticks(double min, double max, int targetCount, PlotAxisScale scale) {
        if (scale == PlotAxisScale.TIME) {
            return TimeAxisMapping.ticks(min, max, targetCount);
        }
        if (scale == PlotAxisScale.LOG) {
            return NiceTicks.log(min, max, targetCount);
        }
        return NiceTicks.linear(min, max, targetCount);
    }

    public static double toScreenX(ChartConfig config, double value, double min, double max, PlotAxisScale scale) {
        double left = config.paddingLeft;
        double width = config.width - config.paddingLeft - config.paddingRight;
        if (width <= 0) {
            return left;
        }
        if (scale == PlotAxisScale.TIME) {
            return TimeAxisMapping.mapX(config.width, config.paddingLeft, config.paddingRight,
                    value, min, max);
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
