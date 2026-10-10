package com.yishape.lab.math.data;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Bugfix tests for defect 15b: {@code fillNaWithMean()} computed {@code meanValue()}
 * over a vector containing NaN, so the mean was NaN and every missing cell was
 * filled with NaN (a no-op).
 */
class DataFrameFillNaMeanBugfixTest {

    private static DataFrame frameOf(Column... cols) {
        return new DataFrame(Arrays.asList(cols));
    }

    private static Column numeric(String name, Object... vals) {
        Column c = new Column();
        c.setName(name);
        c.setColumnType(ColumnType.Numeric);
        c.setData(new ArrayList<>(Arrays.asList(vals)));
        return c;
    }

    @Test
    void fillNaWithMean_skipsNaNInMean() {
        // [2.0, NaN, 4.0] -> mean of observed = 3.0 -> [2.0, 3.0, 4.0]
        DataFrame df = frameOf(numeric("x", 2.0, Double.NaN, 4.0));
        DataFrame filled = df.fillNaWithMean();

        List<Object> vals = filled.get(0).getData();
        assertEquals(2.0, (Double) vals.get(0), 1e-12);
        assertEquals(3.0, (Double) vals.get(1), 1e-12);
        assertEquals(4.0, (Double) vals.get(2), 1e-12);
        assertEquals(0, filled.missingCount());
    }

    @Test
    void fillNaWithMean_skipsNullInMean() {
        // null is also a missing marker
        DataFrame df = frameOf(numeric("x", 1.0, null, 3.0, Double.NaN, 5.0));
        DataFrame filled = df.fillNaWithMean();

        List<Object> vals = filled.get(0).getData();
        // observed = {1,3,5}, mean = 3
        assertEquals(3.0, (Double) vals.get(1), 1e-12);
        assertEquals(3.0, (Double) vals.get(3), 1e-12);
        assertEquals(0, filled.missingCount());
    }

    @Test
    void fillNaWithMean_allNaNColumnLeftUnchanged() {
        DataFrame df = frameOf(numeric("x", Double.NaN, Double.NaN, Double.NaN));
        DataFrame filled = df.fillNaWithMean();

        List<Object> vals = filled.get(0).getData();
        assertTrue(Double.isNaN((Double) vals.get(0)));
        assertTrue(Double.isNaN((Double) vals.get(1)));
        assertTrue(Double.isNaN((Double) vals.get(2)));
        assertEquals(3, filled.missingCount());
    }

    @Test
    void fillNaWithMean_stringColumnUntouched() {
        Column s = new Column();
        s.setName("label");
        s.setColumnType(ColumnType.String);
        s.setData(Arrays.asList("a", "b", "c"));

        DataFrame df = frameOf(numeric("x", 1.0, 2.0, 3.0), s);
        DataFrame filled = df.fillNaWithMean();

        assertEquals(Arrays.asList("a", "b", "c"), filled.get(1).getData());
        assertEquals(ColumnType.String, filled.get(1).getColumnType());
    }

    @Test
    void fillNaWithMean_cleanColumnUnchanged() {
        DataFrame df = frameOf(numeric("x", 1.0, 2.0, 3.0));
        DataFrame filled = df.fillNaWithMean();
        assertEquals(Arrays.asList(1.0, 2.0, 3.0), filled.get(0).getData());
    }

    @Test
    void fillNaWithMean_multipleColumnsIndependent() {
        DataFrame df = frameOf(
                numeric("a", 1.0, Double.NaN, 5.0),   // mean 3
                numeric("b", 10.0, 20.0, Double.NaN)   // mean 15
        );
        DataFrame filled = df.fillNaWithMean();
        assertEquals(3.0, (Double) filled.get(0).getData().get(1), 1e-12);
        assertEquals(15.0, (Double) filled.get(1).getData().get(2), 1e-12);
        assertEquals(0, filled.missingCount());
    }
}
