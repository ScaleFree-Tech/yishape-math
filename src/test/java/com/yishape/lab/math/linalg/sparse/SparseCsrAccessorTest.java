package com.yishape.lab.math.linalg.sparse;

import static org.junit.jupiter.api.Assertions.*;
import org.junit.jupiter.api.Test;

public class SparseCsrAccessorTest {

    @Test void csrAccessorFromCsrInput() {
        //    [0 2 0]
        // A =[0 0 3]  CSR: rowPtr=[0,1,2,2], colInd=[1,2], values=[2,3]
        //    [0 0 0]
        int[] rowPtr = {0, 1, 2, 2};
        int[] colInd = {1, 2};
        double[] values = {2.0, 3.0};
        ISparseMatrix A = ISparseMatrix.fromCSR(rowPtr, colInd, values, 3, 3);
        assertArrayEquals(new int[]{0, 1, 2, 2}, A.csrRowPtr());
        assertArrayEquals(new int[]{1, 2}, A.csrColInd());
        assertArrayEquals(new double[]{2.0, 3.0}, A.csrValues(), 1e-15);
    }

    @Test void csrAccessorFromCooInput() {
        // [0 2 0; 0 0 3; 0 0 0] as COO
        int[] r = {0, 1};
        int[] c = {1, 2};
        double[] v = {2.0, 3.0};
        ISparseMatrix A = ISparseMatrix.fromCOO(r, c, v, 3, 3);
        // Must auto-convert to CSR and return correct CSR components
        assertArrayEquals(new int[]{0, 1, 2, 2}, A.csrRowPtr());
        assertArrayEquals(new int[]{1, 2}, A.csrColInd());
        assertArrayEquals(new double[]{2.0, 3.0}, A.csrValues(), 1e-15);
    }

    @Test void csrAccessorFromCscInput() {
        int[] colPtr = {0, 0, 1, 2};
        int[] rowInd = {0, 1};
        double[] values = {2.0, 3.0};
        ISparseMatrix A = ISparseMatrix.fromCSC(colPtr, rowInd, values, 3, 3);
        // (0,1)=2, (1,2)=3 → CSR row 0 has col 1, row 1 has col 2
        assertArrayEquals(new int[]{0, 1, 2, 2}, A.csrRowPtr());
        assertArrayEquals(new int[]{1, 2}, A.csrColInd());
    }
}
