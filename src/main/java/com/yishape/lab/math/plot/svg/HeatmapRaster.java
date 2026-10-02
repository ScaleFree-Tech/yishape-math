package com.yishape.lab.math.plot.svg;

/**
 * 将 data[rows][cols] 聚合到 outR×outC（块均值，NaN 块忽略）。
 * 用于 heatmap/hexbin 大数据降采样，防 SVG 每格一 rect 的 DOM 爆炸。
 */
public final class HeatmapRaster {

    private HeatmapRaster() {
    }

    public static double[][] aggregate(double[][] data, int outR, int outC) {
        int R = data.length;
        int C = R == 0 ? 0 : data[0].length;
        outR = Math.max(1, Math.min(outR, Math.max(1, R)));
        outC = Math.max(1, Math.min(outC, Math.max(1, C)));
        double[][] out = new double[outR][outC];
        for (int or = 0; or < outR; or++) {
            int r0 = or * R / outR;
            int r1 = Math.max(r0 + 1, (or + 1) * R / outR);
            for (int oc = 0; oc < outC; oc++) {
                int c0 = oc * C / outC;
                int c1 = Math.max(c0 + 1, (oc + 1) * C / outC);
                double sum = 0;
                int cnt = 0;
                for (int r = r0; r < r1 && r < R; r++) {
                    for (int c = c0; c < c1 && c < C; c++) {
                        double v = data[r][c];
                        if (Double.isFinite(v)) {
                            sum += v;
                            cnt++;
                        }
                    }
                }
                out[or][oc] = cnt == 0 ? Double.NaN : sum / cnt;
            }
        }
        return out;
    }

    /** 从 IMatrix 物化 double[][]。 */
    public static double[][] fromMatrix(com.yishape.lab.math.linalg.IMatrix<?> m) {
        int R = m.getRowNum();
        int C = m.getColNum();
        double[][] d = new double[R][C];
        for (int i = 0; i < R; i++) {
            for (int j = 0; j < C; j++) {
                Object v = m.get(i, j);
                d[i][j] = (v instanceof Number num) ? num.doubleValue() : Double.NaN;
            }
        }
        return d;
    }
}
