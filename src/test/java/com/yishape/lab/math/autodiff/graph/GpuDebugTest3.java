package com.yishape.lab.math.autodiff.graph;

import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffVector;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.autodiff.impl.RereDiffVector;
import com.yishape.lab.math.compute.gpu.GpuOptionalRuntime;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

public class GpuDebugTest3 {
    @BeforeAll
    static void setup() {
        System.setProperty("yishape.gpu.minElements", "0");
        System.setProperty("yishape.gpu.minAvgNodeElems", "0");
        GpuGraphExecutor.resetCooldown();
    }

    private IDiffVector noFusion(IDiffVector x) { return x.abs(); }
    private RereDiffVector lossOf(IDiffVector w, IDiffVector x) {
        return (RereDiffVector) noFusion(w.mul(x)).sum();
    }

    @Test
    void debugBinaryData() {
        if (!GpuOptionalRuntime.isGpuAvailable()) return;
        IDiffVector w = AD.vector(new double[]{2, 2, 2});
        IDiffVector x = AD.vector(new double[]{3, 4, 5});
        RereDiffVector loss = lossOf(w, x);
        RereDiffTensor root = loss.tensor;
        
        // Serialize graph manually
        var order = new java.util.ArrayList<RereDiffTensor>();
        var visited = new java.util.HashSet<RereDiffTensor>();
        root.buildTopo(order, visited);
        
        System.out.println("[DBG3] Topology order:");
        for (int i = 0; i < order.size(); i++) {
            RereDiffTensor n = order.get(i);
            System.out.println("[DBG3]   [" + i + "] op=" + n.opTag() + " shape=" + java.util.Arrays.toString(n.shape()) 
                + " exportShape=" + java.util.Arrays.toString(n.exportShape())
                + " isLeaf=" + n.isLeaf() 
                + " value=" + (n.value() != null ? java.util.Arrays.toString(java.util.Arrays.copyOf(n.value().toFloatArray(), Math.min(6, (int)n.value().totalSize()))) : "null"));
        }
        
        // Call tryExecutePureInternal directly and inspect the binary data
        // First, create the cached graph to see what dataOffsets look like
        int sh = com.yishape.lab.math.autodiff.graph.ExportShapeValidator.computeStructureHash(order);
        long sh64 = com.yishape.lab.math.autodiff.graph.ExportShapeValidator.computeStructureHash64(order);
        
        var cached = com.yishape.lab.math.autodiff.graph.binary.TensorBinaryProtocol.serializeGraphCached(root, order, sh, sh64);
        byte[] data1 = cached.updateLeafData(order);
        System.out.println("[DBG3] Skeleton data length=" + data1.length);
        
        // Execute first time
        byte[] result1 = GpuOptionalRuntime.tryExecuteGraphBinary(data1);
        System.out.println("[DBG3] Result1 length=" + (result1 != null ? result1.length : "null"));
        
        // Execute second time with SAME data (not a new skeleton, same byte array)
        byte[] data2 = cached.updateLeafData(order);
        System.out.println("[DBG3] Data1 == Data2 (same object)? " + (data1 == data2));
        System.out.println("[DBG3] Data1 content equals Data2? " + java.util.Arrays.equals(data1, data2));
        
        byte[] result2 = GpuOptionalRuntime.tryExecuteGraphBinary(data2);
        System.out.println("[DBG3] Result2 length=" + (result2 != null ? result2.length : "null"));
        
        // Compare results
        if (result1 != null && result2 != null) {
            System.out.println("[DBG3] Results equal? " + java.util.Arrays.equals(result1, result2));
            // Parse both results
            var buf1 = java.nio.ByteBuffer.wrap(result1).order(java.nio.ByteOrder.LITTLE_ENDIAN);
            var parsed1 = com.yishape.lab.math.autodiff.graph.binary.BinaryProtocol.deserializeResult(buf1);
            var buf2 = java.nio.ByteBuffer.wrap(result2).order(java.nio.ByteOrder.LITTLE_ENDIAN);
            var parsed2 = com.yishape.lab.math.autodiff.graph.binary.BinaryProtocol.deserializeResult(buf2);
            System.out.println("[DBG3] Loss1=" + parsed1.loss() + " Loss2=" + parsed2.loss());
            for (int i = 0; i < parsed1.grads().size(); i++) {
                System.out.println("[DBG3] Grad1[" + i + "]=" + java.util.Arrays.toString(parsed1.grads().get(i)));
                System.out.println("[DBG3] Grad2[" + i + "]=" + java.util.Arrays.toString(parsed2.grads().get(i)));
            }
        }
    }
}
