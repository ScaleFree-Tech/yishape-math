package com.yishape.lab.math.plot.svg;

import com.yishape.lab.math.plot.PlotAxisScale;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class TimeAxisMappingTest {
    private static final double T0 = 1704067200000.0; // 2024-01-01T00:00:00Z
    private static final double T1 = 1704153600000.0; // 2024-01-02T00:00:00Z

    @Test
    void linearTimeMappingMonotonic() {
        double p0 = TimeAxisMapping.mapX(400, 80, 50, T0, T0, T1);
        double p1 = TimeAxisMapping.mapX(400, 80, 50, T1, T0, T1);
        assertTrue(p1 > p0);
    }

    @Test
    void timeTicksAreCalendarFriendly() {
        double[] ts = TimeAxisMapping.ticks(T0, T1, 4);
        assertTrue(ts.length >= 2);
        for (double t : ts) {
            double hour = (t % 86400000.0) / 3600000.0;
            assertEquals(hour, Math.floor(hour), 1e-6, "tick should align to whole hours");
        }
    }

    @Test
    void axisScaleMappingDispatchesTime() {
        double[] ts = AxisScaleMapping.ticks(T0, T1, 4, PlotAxisScale.TIME);
        assertTrue(ts.length >= 2);
    }
}