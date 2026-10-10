package com.yishape.lab.math.data;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Bugfix tests for defect 15a: {@code shuffle(long seed)} and {@code trainTestSplit}
 * ignored the seed and drew from the default (time-seeded) RNG, so the documented
 * reproducibility was false.
 */
class DataFrameSeedBugfixTest {

    private static DataFrame sequenceFrame(int n) {
        Column c = new Column();
        c.setName("x");
        c.setColumnType(ColumnType.Numeric);
        List<Object> data = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            data.add((double) i);
        }
        c.setData(data);
        return new DataFrame(List.of(c));
    }

    private static List<Object> colValues(DataFrame df) {
        return df.get(0).getData();
    }

    @Test
    void shuffle_sameSeed_identicalOrder() {
        DataFrame df = sequenceFrame(30);
        DataFrame s1 = df.shuffle(42L);
        DataFrame s2 = df.shuffle(42L);
        assertEquals(colValues(s1), colValues(s2),
                "same seed must produce identical row order");
    }

    @Test
    void shuffle_differentSeeds_differentOrder() {
        DataFrame df = sequenceFrame(30);
        DataFrame s1 = df.shuffle(42L);
        DataFrame s2 = df.shuffle(43L);
        assertNotEquals(colValues(s1), colValues(s2),
                "different seeds should produce different row order");
    }

    @Test
    void shuffle_preservesRowCountAndValues() {
        DataFrame df = sequenceFrame(25);
        DataFrame s = df.shuffle(7L);
        assertEquals(25, s.getRowCount());
        List<Object> vals = colValues(s);
        List<Object> sorted = new ArrayList<>(vals);
        sorted.sort((a, b) -> Double.compare((Double) a, (Double) b));
        assertEquals(colValues(df), sorted);
    }

    @Test
    void trainTestSplit_seeded_reproducible() {
        DataFrame df = sequenceFrame(50);
        DataFrame[] a = df.trainTestSplit(0.8, 42L);
        DataFrame[] b = df.trainTestSplit(0.8, 42L);
        assertEquals(colValues(a[0]), colValues(b[0]), "train rows must be reproducible");
        assertEquals(colValues(a[1]), colValues(b[1]), "test rows must be reproducible");
    }

    @Test
    void trainTestSplit_seeded_disjointCovering() {
        DataFrame df = sequenceFrame(50);
        DataFrame[] splits = df.trainTestSplit(0.8, 42L);
        List<Object> train = colValues(splits[0]);
        List<Object> test = colValues(splits[1]);
        assertEquals(40, train.size());
        assertEquals(10, test.size());

        boolean[] seen = new boolean[50];
        for (Object v : train) {
            int i = ((Double) v).intValue();
            assertFalse(seen[i], "train value " + i + " duplicated");
            seen[i] = true;
        }
        for (Object v : test) {
            int i = ((Double) v).intValue();
            assertFalse(seen[i], "test value " + i + " overlaps train");
            seen[i] = true;
        }
        for (int i = 0; i < 50; i++) {
            assertTrue(seen[i], "index " + i + " missing from train+test");
        }
    }

    @Test
    void trainTestSplit_seeded_differentSeeds_differ() {
        DataFrame df = sequenceFrame(50);
        DataFrame[] a = df.trainTestSplit(0.8, 1L);
        DataFrame[] b = df.trainTestSplit(0.8, 2L);
        assertNotEquals(colValues(a[0]), colValues(b[0]),
                "different seeds should produce different train sets");
    }
}
