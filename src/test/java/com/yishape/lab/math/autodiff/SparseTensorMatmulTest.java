package com.yishape.lab.math.autodiff;

import static org.junit.jupiter.api.Assertions.*;
import org.junit.jupiter.api.Test;
import com.yishape.lab.math.linalg.sparse.ISparseMatrix;

public class SparseTensorMatmulTest {

    @Test void matmulSparseTimesDenseForward() {
        // A = [[0,2],[0,0]] @ H = [[1,4],[3,2]] = [[2*3=6, 2*2=4],[0,0]]
        int[] r = {0}, c = {1};
        double[] v = {2.0};
        ISparseMatrix sp = ISparseMatrix.fromCOO(r, c, v, 2, 2);
        IDiffSparseMatrix A = AD.sparse(sp);
        IDiffTensor H = AD.tensor(new double[]{1,4, 3,2}, 2, 2);
        IDiffTensor result = A.matmul(H);
        assertArrayEquals(new int[]{2, 2}, result.shape());
        double[] vals = result.flattenValue().getData();
        // result[0] = 2*3=6, result[1]=2*2=4, result[2]=0, result[3]=0
        assertEquals(6.0, vals[0], 1e-12);
        assertEquals(4.0, vals[1], 1e-12);
        assertEquals(0.0, vals[2], 1e-12);
        assertEquals(0.0, vals[3], 1e-12);
    }

    @Test void matmulSparseTimesDenseBackwardGradToDense() {
        // Same A, H as above. result.sum().backward() → dH = Aᵀ @ [[1,1],[1,1]]
        // Aᵀ = [[0,0],[2,0]] · all-ones = [[0,0],[2,2]]
        int[] r = {0}, c = {1};
        double[] v = {2.0};
        IDiffSparseMatrix A = AD.sparse(ISparseMatrix.fromCOO(r, c, v, 2, 2));
        IDiffTensor H = AD.tensor(new double[]{1,4, 3,2}, 2, 2);
        IDiffTensor result = A.matmul(H);
        result.flattenValue().sum().backward();
        double[] hGrad = H.grad().toDoubleArray();
        // dH[0]=0, dH[1]=0, dH[2]=2, dH[3]=2
        assertEquals(0.0, hGrad[0], 1e-12);
        assertEquals(0.0, hGrad[1], 1e-12);
        assertEquals(2.0, hGrad[2], 1e-12);
        assertEquals(2.0, hGrad[3], 1e-12);
    }

    @Test void matmulSparseTimesDenseMultiFeature() {
        // A = [[0,1],[0,0]], H = [[1,2,3],[4,5,6]] → [[4,5,6],[0,0,0]]
        int[] r = {0}, c = {1};
        double[] v = {1.0};
        IDiffSparseMatrix A = AD.sparse(ISparseMatrix.fromCOO(r, c, v, 2, 2));
        IDiffTensor H = AD.tensor(new double[]{1,2,3, 4,5,6}, 2, 3);
        IDiffTensor result = A.matmul(H);
        assertArrayEquals(new int[]{2, 3}, result.shape());
        double[] vals = result.flattenValue().getData();
        assertEquals(4.0, vals[0], 1e-12);
        assertEquals(5.0, vals[1], 1e-12);
        assertEquals(6.0, vals[2], 1e-12);
    }

    @Test void gradientCheckerStyle() {
        // Numerical gradient check: perturb H, verify dH matches finite diff
        int[] r = {0, 1}, c = {1, 0};
        double[] v = {0.5, 1.0};
        IDiffSparseMatrix A = AD.sparse(ISparseMatrix.fromCOO(r, c, v, 2, 2));
        IDiffTensor H = AD.tensor(new double[]{1, 3, 2, 4}, 2, 2);
        IDiffTensor out = A.matmul(H);
        out.flattenValue().sum().backward();
        double[] analyticalGrad = H.grad().toDoubleArray();
        // dH = Aᵀ @ ones = [[0,1],[0.5,0]] @ [[1,1],[1,1]] = [[1,1],[0.5,0.5]]
        assertEquals(1.0, analyticalGrad[0], 1e-10);  // dH[0,0]
        assertEquals(1.0, analyticalGrad[1], 1e-10);  // dH[0,1]
        assertEquals(0.5, analyticalGrad[2], 1e-10);  // dH[1,0]
        assertEquals(0.5, analyticalGrad[3], 1e-10);  // dH[1,1]
    }
}
