package com.yishape.lab.math.plot.svg;

import java.util.ArrayList;
import java.util.List;

/**
 * 轴刻度 nice-number 生成器（1-2-5 线性 / 十进制对数）。
 * <p>2026-10-02：此前主路径无 nice-number 算法——线性轴出 0.333/0.667，
 * log 轴出 2/5.62/15.85 之类几何插值标签；唯一的 1-2-5 实现埋在
 * {@code SvgCandlestickRenderer} 私有方法中。本类提取为共享工具。</p>
 */
public final class NiceTicks {

    /** 与 AxisScaleMapping.LOG_EPS 一致：非正数在 log 轴上的替身 */
    static final double LOG_EPS = 1e-300;
    private static final int MAX_TICKS = 64;

    private NiceTicks() {
    }

    /**
     * 线性轴 1-2-5 nice ticks，覆盖 [min, max]（可略向外扩展到整 step 边界）。
     *
     * @param min 数据最小值
     * @param max 数据最大值
     * @param targetCount 目标刻度数（>=2）
     * @return 升序刻度值数组，长度 >= 1
     */
    public static double[] linear(double min, double max, int targetCount) {
        if (!Double.isFinite(min) || !Double.isFinite(max)) {
            return new double[]{0.0, 1.0};
        }
        if (max < min) {
            double t = min;
            min = max;
            max = t;
        }
        if (targetCount < 2) {
            targetCount = 2;
        }
        if (max - min < 1e-15) {
            double pad = Math.abs(max) > 1e-6 ? Math.abs(max) * 0.05 : 0.5;
            return new double[]{max - pad, max, max + pad};
        }
        double span = max - min;
        double rawStep = span / (targetCount - 1);
        double exp = Math.floor(Math.log10(rawStep));
        double pow = Math.pow(10.0, exp);
        double err = rawStep / pow;
        double nf = err <= 1.0 ? 1.0 : err <= 2.0 ? 2.0 : err <= 5.0 ? 5.0 : 10.0;
        double step = nf * pow;
        double lo = Math.floor(min / step) * step;
        double hi = Math.ceil(max / step) * step;
        int n = (int) Math.floor((hi - lo) / step + 0.5) + 1;
        if (n < 2 || n > MAX_TICKS) {
            return new double[]{min, max};
        }
        double[] ticks = new double[n];
        for (int i = 0; i < n; i++) {
            ticks[i] = clean(lo + i * step, step);
        }
        return ticks;
    }

    /**
     * 对数轴（底 10）ticks：1/2/5 × 10^k，过密时退化为纯十进制。
     * 非正 min/max 以 LOG_EPS 替身参与（调用方应已 log.warn）。
     */
    public static double[] log(double min, double max, int targetCount) {
        double lo = min <= 0 || !Double.isFinite(min) ? LOG_EPS : min;
        double hi = max <= 0 || !Double.isFinite(max) ? lo * 10 : max;
        if (hi <= lo) {
            hi = lo * 10;
        }
        if (targetCount < 2) {
            targetCount = 2;
        }
        int loExp = (int) Math.floor(Math.log10(lo));
        int hiExp = (int) Math.ceil(Math.log10(hi));
        // 防御：跨度过大时只取端点十进制
        if (hiExp - loExp > 20) {
            return new double[]{lo, hi};
        }

        List<Double> candidates = new ArrayList<>();
        for (int e = loExp; e <= hiExp; e++) {
            double decade = Math.pow(10.0, e);
            for (double m : new double[]{1.0, 2.0, 5.0}) {
                double v = m * decade;
                if (v >= lo * (1.0 - 1e-12) && v <= hi * (1.0 + 1e-12)) {
                    candidates.add(v);
                }
            }
        }
        if (candidates.isEmpty()) {
            return new double[]{lo, hi};
        }

        if (candidates.size() > targetCount + 1) {
            List<Double> decades = new ArrayList<>();
            for (int e = loExp; e <= hiExp; e++) {
                double v = Math.pow(10.0, e);
                if (v >= lo * (1.0 - 1e-12) && v <= hi * (1.0 + 1e-12)) {
                    decades.add(v);
                }
            }
            if (decades.size() >= 2) {
                candidates = decades;
            } else {
                int stride = (int) Math.ceil(candidates.size() / (double) (targetCount + 1));
                List<Double> thinned = new ArrayList<>();
                for (int i = 0; i < candidates.size(); i += stride) {
                    thinned.add(candidates.get(i));
                }
                double last = candidates.get(candidates.size() - 1);
                if (thinned.get(thinned.size() - 1) != last) {
                    thinned.add(last);
                }
                candidates = thinned;
            }
        }

        double[] result = new double[candidates.size()];
        for (int i = 0; i < result.length; i++) {
            result[i] = candidates.get(i);
        }
        return result;
    }

    /** 按 step 有效小数位清理浮点噪声（0.30000000000000004 → 0.3） */
    private static double clean(double v, double step) {
        if (Math.abs(v) < step * 1e-9) {
            return 0.0;
        }
        int decimals = Math.max(0, (int) -Math.floor(Math.log10(step)) + 1);
        double p = Math.pow(10.0, Math.min(decimals, 15));
        return Math.round(v * p) / p;
    }
}
