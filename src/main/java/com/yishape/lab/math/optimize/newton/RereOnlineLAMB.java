package com.yishape.lab.math.optimize.newton;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.optimize.IOnlineOptimizer;
import com.yishape.lab.util.YishapeLogger;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Online LAMB optimizer (Layer-wise Adaptive Moments optimizer for Batch training).
 *
 * <p>LAMB extends Adam with layer-wise trust ratio scaling, enabling stable training
 * with very large batch sizes (up to 65536). Each layer's update is scaled by the
 * ratio of the parameter norm to the update norm.</p>
 *
 * <pre>
 * m_t = β₁ * m_{t-1} + (1-β₁) * g_t                    # first moment
 * v_t = β₂ * v_{t-1} + (1-β₂) * g_t²                   # second moment
 * m̂_t = m_t / (1-β₁^t)                                 # bias correction
 * v̂_t = v_t / (1-β₂^t)                                 # bias correction
 * u_t = m̂_t / (√v̂_t + ε) + λ * θ_t                    # Adam update + weight decay
 * r_t = ‖θ_t‖₂ / ‖u_t‖₂                               # layer-wise trust ratio
 * θ_t = θ_{t-1} - α * r_t * u_t                         # parameter update
 * </pre>
 *
 * <h3>Features:</h3>
 * <ul>
 *   <li>Layer-wise adaptive learning rates via trust ratio</li>
 *   <li>Stable with large batch sizes (65536+)</li>
 *   <li>Decoupled weight decay (like AdamW)</li>
 *   <li>Backward-compatible with Adam when trust ratio = 1</li>
 * </ul>
 *
 * @see IOnlineOptimizer
 */
public class RereOnlineLAMB implements IOnlineOptimizer {

    private static final YishapeLogger log = YishapeLogger.getLogger(RereOnlineLAMB.class);

    private float learningRate = 0.001f;
    private float beta1 = 0.9f;
    private float beta2 = 0.999f;
    private float epsilon = 1e-6f;
    private float weightDecay = 0.01f;
    private boolean verbose = false;
    private boolean skipGradientValidation = false;

    private IVector currentParams = null;
    private IVector m = null;
    private IVector v = null;
    private int currentStep = 0;
    private boolean initialized = false;

    public RereOnlineLAMB() {}

    public RereOnlineLAMB(float learningRate) {
        setLearningRate((float)learningRate);
    }

    public RereOnlineLAMB(float learningRate, float beta1, float beta2) {
        setLearningRate((float)learningRate);
        setBeta1(beta1);
        setBeta2(beta2);
    }

    public RereOnlineLAMB(float learningRate, float beta1, float beta2, float weightDecay) {
        setLearningRate((float)learningRate);
        setBeta1(beta1);
        setBeta2(beta2);
        setWeightDecay(weightDecay);
    }

    public RereOnlineLAMB(float learningRate, float beta1, float beta2, float epsilon, float weightDecay) {
        setLearningRate((float)learningRate);
        setBeta1(beta1);
        setBeta2(beta2);
        setEpsilon(epsilon);
        setWeightDecay(weightDecay);
    }

    @Override
    public void initialize(IVector initialParams) {
        if (initialParams == null) {
            throw new IllegalArgumentException("初始参数不能为null");
        }
        // AD-HIGH-12: float-backed copy — step() casts currentParams/m/v to IFloatVector
        com.yishape.lab.math.linalg.IFloatVector fp = OptimizerParams.asFloatCopy(initialParams);
        this.currentParams = fp;
        this.m = fp.copy().multiplyByScalar(0.0);
        this.v = fp.copy().multiplyByScalar(0.0);
        this.currentStep = 0;
        this.initialized = true;
        if (verbose) {
            log.debug("LAMB 已初始化，参数维度: {}", initialParams.size());
        }
    }

    @Override
    public IVector step(IVector gradient) {
        if (!initialized) {
            throw new IllegalStateException("优化器未初始化，请先调用 initialize()");
        }
        if (gradient == null) {
            throw new IllegalArgumentException("梯度不能为null");
        }
        if (gradient.size() != currentParams.size()) {
            throw new IllegalArgumentException("梯度维度不匹配");
        }
        if (!skipGradientValidation) {
            for (int i = 0; i < gradient.size(); i++) {
                float val = (float)gradient.get(i);
                if (Float.isNaN(val) || Float.isInfinite(val)) {
                    throw new IllegalArgumentException("梯度包含无效值 (NaN 或 Infinity)");
                }
            }
        }

        currentStep++;

        float[] p = ((com.yishape.lab.math.linalg.IFloatVector) currentParams).getData();
        float[] mArr = ((com.yishape.lab.math.linalg.IFloatVector) m).getData();
        float[] vArr = ((com.yishape.lab.math.linalg.IFloatVector) v).getData();
        float[] g = ((com.yishape.lab.math.linalg.IFloatVector) gradient).getData();
        int n = p.length;

        float[] newM = new float[n];
        float[] newV = new float[n];
        float[] uArr = new float[n];
        float[] newP = new float[n];

        float bc1 = (float)Math.max(1.0 - Math.pow(beta1, currentStep), 1e-12);
        float bc2 = (float)Math.max(1.0 - Math.pow(beta2, currentStep), 1e-12);
        float invBc1 = 1.0f / bc1;
        float invBc2 = 1.0f / bc2;
        float oneMinusBeta1 = 1.0f - beta1;
        float oneMinusBeta2 = 1.0f - beta2;
        float wd = weightDecay;
        float eps = epsilon;
        float lr = learningRate;

        float paramNormSq = 0.0f;
        float updateNormSq = 0.0f;
        for (int i = 0; i < n; i++) {
            float mi = Math.fma(beta1, mArr[i], oneMinusBeta1 * g[i]);
            newM[i] = mi;
            float giSq = g[i] * g[i];
            float vi = Math.fma(beta2, vArr[i], oneMinusBeta2 * giSq);
            newV[i] = vi;
            float ui = (float)(mi * invBc1 / (Math.sqrt(vi * invBc2) + eps)) + wd * p[i];
            uArr[i] = ui;
            paramNormSq += p[i] * p[i];
            updateNormSq += ui * ui;
        }

        float trustRatio = (float)(Math.sqrt(paramNormSq) / (Math.sqrt(updateNormSq) + 1e-12f));

        for (int i = 0; i < n; i++) {
            newP[i] = p[i] - lr * trustRatio * uArr[i];
        }

        currentParams = com.yishape.lab.math.linalg.IFloatVector.of(newP);
        m = com.yishape.lab.math.linalg.IFloatVector.of(newM);
        v = com.yishape.lab.math.linalg.IFloatVector.of(newV);

        if (verbose && currentStep % 1000 == 0) {
            log.debug("LAMB step {}: lr={}, trustRatio={}", currentStep, learningRate, trustRatio);
        }

        return currentParams.copy();
    }

    @Override
    public IVector step(IVector gradient, float loss) {
        return step(gradient);
    }

    @Override
    public IVector getCurrentParams() {
        if (!initialized) throw new IllegalStateException("优化器未初始化");
        return currentParams.copy();
    }

    @Override
    public void setCurrentParams(IVector params) {
        if (params == null) throw new IllegalArgumentException("参数不能为null");
        // AD-HIGH-12: float-backed copy — step() casts currentParams/m/v to IFloatVector
        com.yishape.lab.math.linalg.IFloatVector fp = OptimizerParams.asFloatCopy(params);
        this.currentParams = fp;
        if (initialized) {
            this.m = fp.copy().multiplyByScalar(0.0);
            this.v = fp.copy().multiplyByScalar(0.0);
        }
        if (!initialized) initialize(params);
    }

    @Override
    public float getCurrentLearningRate() { return learningRate; }

    @Override
    public void setLearningRate(float learningRate) {
        if (learningRate <= 0.0 || Float.isNaN(learningRate) || Float.isInfinite(learningRate)) {
            throw new IllegalArgumentException("学习率必须大于0");
        }
        this.learningRate = learningRate;
    }

    @Override
    public int getCurrentStep() { return currentStep; }

    @Override
    public void reset() {
        this.currentParams = null;
        this.m = null;
        this.v = null;
        this.currentStep = 0;
        this.initialized = false;
    }

    @Override
    public boolean isInitialized() { return initialized; }

    @Override
    public IOnlineOptimizer clone() {
        RereOnlineLAMB c = new RereOnlineLAMB(learningRate, beta1, beta2, epsilon, weightDecay);
        c.verbose = this.verbose;
        c.skipGradientValidation = this.skipGradientValidation;
        if (initialized) {
            c.currentParams = this.currentParams.copy();
            c.m = this.m.copy();
            c.v = this.v.copy();
            c.currentStep = this.currentStep;
            c.initialized = true;
        }
        return c;
    }

    // ---- getters/setters ----

    public float getBeta1() { return beta1; }
    public RereOnlineLAMB setBeta1(float beta1) {
        if (beta1 < 0.0 || beta1 >= 1.0) throw new IllegalArgumentException("beta1 必须在 [0, 1)");
        this.beta1 = beta1;
        return this;
    }

    public float getBeta2() { return beta2; }
    public RereOnlineLAMB setBeta2(float beta2) {
        if (beta2 < 0.0 || beta2 >= 1.0) throw new IllegalArgumentException("beta2 必须在 [0, 1)");
        this.beta2 = beta2;
        return this;
    }

    public float getEpsilon() { return epsilon; }
    public RereOnlineLAMB setEpsilon(float epsilon) {
        if (epsilon <= 0.0) throw new IllegalArgumentException("epsilon 必须大于0");
        this.epsilon = epsilon;
        return this;
    }

    public float getWeightDecay() { return weightDecay; }
    public RereOnlineLAMB setWeightDecay(float weightDecay) {
        if (weightDecay < 0.0) throw new IllegalArgumentException("权重衰减必须 >= 0");
        this.weightDecay = weightDecay;
        return this;
    }

    public boolean isVerbose() { return verbose; }
    public RereOnlineLAMB setVerbose(boolean verbose) { this.verbose = verbose; return this; }

    public boolean isSkipGradientValidation() { return skipGradientValidation; }
    public RereOnlineLAMB setSkipGradientValidation(boolean skip) { this.skipGradientValidation = skip; return this; }

    @Override
    public Map<String, float[]> optimizerStateDict() {
        Map<String, float[]> state = new LinkedHashMap<>();
        state.put("m", toPrimitiveArray(m));
        state.put("v", toPrimitiveArray(v));
        state.put("step", new float[]{currentStep});
        return state;
    }

    @Override
    public void loadOptimizerStateDict(Map<String, float[]> stateDict) {
        float[] mData = stateDict.get("m");
        float[] vData = stateDict.get("v");
        float[] stepData = stateDict.get("step");
        if (mData != null && m == null) m = currentParams.copy().multiplyByScalar(0.0);
        if (mData != null) setVectorData(m, mData);
        if (vData != null) setVectorData(v, vData);
        if (stepData != null && stepData.length > 0) this.currentStep = (int) stepData[0];
    }

    private static float[] toPrimitiveArray(IVector vec) {
        if (vec == null) return new float[0];
        float[] arr = new float[vec.size()];
        for (int i = 0; i < vec.size(); i++) arr[i] = (float)vec.get(i);
        return arr;
    }

    private static void setVectorData(IVector vec, float[] data) {
        if (vec == null || data == null) return;
        int n = Math.min(vec.size(), data.length);
        for (int i = 0; i < n; i++) vec.set(i, data[i]);
    }
}
