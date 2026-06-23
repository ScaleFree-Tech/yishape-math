package com.yishape.lab.math.plot;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import com.yishape.lab.math.linalg.IVector;

/**
 * Series data value object used by chart renderers.
 * Extracted from {@code JavaFxChartRenderer.SeriesData} to serve as shared infrastructure
 * for all plotting backends.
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
}
