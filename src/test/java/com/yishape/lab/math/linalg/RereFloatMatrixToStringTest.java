package com.yishape.lab.math.linalg;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * RereFloatMatrix.toString() pretty-printer contract tests.
 *
 * Pins the format contract ported from {@link RereDoubleMatrix#toString()}:
 * 2 decimal places, -0.00 suppression (round-to-2dp == 0.00 drops the sign),
 * per-column left-padded alignment, single-space column separator, newline row
 * separator, no trailing newline, empty matrix prints "[]".
 */
public class RereFloatMatrixToStringTest {

    @Test
    public void toStringHasNoDefaultIdentityHash() {
        IFloatMatrix m = IFloatMatrix.of(new float[][]{{0.5f, 1.25f}, {2.0f, -3.75f}});
        String s = m.toString();
        assertFalse(s.contains("@"), "pretty printer must not emit Object identity hash: " + s);
    }

    @Test
    public void twoByTwoLayoutMatchesFormatSpec() {
        IFloatMatrix m = IFloatMatrix.of(new float[][]{{0.5f, 1.25f}, {2.0f, -3.75f}});
        // col0: "0.50"/"2.00" width 4; col1: "1.25"/"-3.75" width 5
        assertEquals("0.50  1.25\n2.00 -3.75", m.toString());
    }

    @Test
    public void formatMatchesDoublePrettyPrinterOnEquivalentData() {
        // float-exact values (0.5, 1.25, 2.0, -3.75) so float->double cannot shift digits
        IFloatMatrix fm = IFloatMatrix.of(new float[][]{{0.5f, 1.25f}, {2.0f, -3.75f}});
        IDoubleMatrix dm = IDoubleMatrix.of(new double[][]{{0.5, 1.25}, {2.0, -3.75}});
        assertEquals(dm.toString(), fm.toString());
    }

    @Test
    public void negativeZeroSuppressed() {
        // -1e-9 rounds to 0.00 at 2 decimals -> must print "0.00" not "-0.00"
        IFloatMatrix m = IFloatMatrix.of(new float[][]{{-1e-9f, 1.0f}});
        String s = m.toString();
        assertFalse(s.contains("-0.00"), s);
        assertEquals("0.00 1.00", s);
    }

    @Test
    public void negativeZeroLiteralSuppressed() {
        IFloatMatrix m = IFloatMatrix.of(new float[][]{{-0.0f}});
        assertEquals("0.00", m.toString());
    }

    @Test
    public void multiRowColumnAlignment() {
        IFloatMatrix m = IFloatMatrix.of(new float[][]{{1.0f, -2.5f}, {10.0f, 0.5f}});
        // col0 width 5 ("1.00"/"10.00"), col1 width 5 ("-2.50"/"0.50")
        assertEquals(" 1.00 -2.50\n10.00  0.50", m.toString());
    }

    @Test
    public void emptyMatrix() {
        IFloatMatrix m = IFloatMatrix.of(new float[][]{});
        assertEquals("[]", m.toString());
    }

    @Test
    public void singleRowNoTrailingNewline() {
        IFloatMatrix m = IFloatMatrix.of(new float[][]{{2.0f, -3.75f}});
        assertEquals("2.00 -3.75", m.toString());
        assertFalse(m.toString().endsWith("\n"));
    }
}
