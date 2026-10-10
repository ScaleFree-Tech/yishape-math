package com.yishape.lab.math.signal.wavele;


/**
 * 小波滤波器类 / Wavelet Filters Class
 * <p>
 * 提供各种小波族的滤波器系数和实现，包括Daubechies、Haar、Coiflets、Biorthogonal等。
 * 使用IVector接口进行向量操作，确保与现有代码库的兼容性。
 * </p>
 * <p>
 * Provides filter coefficients and implementations for various wavelet families including Daubechies,
 * Haar, Coiflets, Biorthogonal, etc. Uses IVector interface for vector operations to ensure
 * compatibility with existing codebase.
 * </p>
 *
 * @author lteb2
 * @version 1.0
 * @since 1.0
 */
public class WaveletFilters {

    /**
     * 小波族类型枚举 / Wavelet Family Type Enum
     */
    public enum WaveletFamily {
        HAAR,           // Haar小波族 / Haar wavelet family
        DAUBECHIES,     // Daubechies小波族 / Daubechies wavelet family
        COIFLETS,       // Coiflets小波族 / Coiflets wavelet family
        BIORTHOGONAL,   // 双正交小波族 / Biorthogonal wavelet family
        SYMLETS,        // Symlets小波族 / Symlets wavelet family
        REVERSE_BIORTHOGONAL  // 反向双正交小波族 / Reverse biorthogonal wavelet family
    }

    /**
     * 小波滤波器系数结构 / Wavelet Filter Coefficients Structure
     */
    public static class FilterCoefficients {
        public double[] lowPass;        // 低通滤波器系数 / Low-pass filter coefficients
        public double[] highPass;       // 高通滤波器系数 / High-pass filter coefficients
        public double[] lowPassRecon;   // 重建低通滤波器系数 / Reconstruction low-pass filter coefficients
        public double[] highPassRecon;  // 重建高通滤波器系数 / Reconstruction high-pass filter coefficients
        public String name;             // 小波名称 / Wavelet name
        
        public FilterCoefficients(double[] lowPass, double[] highPass, 
                                double[] lowPassRecon, double[] highPassRecon, String name) {
            this.lowPass = lowPass;
            this.highPass = highPass;
            this.lowPassRecon = lowPassRecon;
            this.highPassRecon = highPassRecon;
            this.name = name;
        }
    }

    /**
     * 获取小波滤波器系数 / Get Wavelet Filter Coefficients
     * <p>
     * 根据小波族类型和参数获取对应的滤波器系数。
     * Get corresponding filter coefficients based on wavelet family type and parameters.
     * </p>
     *
     * @param family 小波族类型 / Wavelet family type
     * @param order 小波阶数 / Wavelet order
     * @return 滤波器系数 / Filter coefficients
     */
    public static FilterCoefficients getFilterCoefficients(WaveletFamily family, int order) {
        switch (family) {
            case HAAR:
                return getHaarCoefficients();
            case DAUBECHIES:
                return getDaubechiesCoefficients(order);
            case COIFLETS:
                return getCoifletsCoefficients(order);
            case BIORTHOGONAL:
                return getBiorthogonalCoefficients(order);
            case SYMLETS:
                return getSymletsCoefficients(order);
            case REVERSE_BIORTHOGONAL:
                return getReverseBiorthogonalCoefficients(order);
            default:
                throw new IllegalArgumentException("不支持的小波族类型");
        }
    }

    /**
     * 获取Haar小波滤波器系数 / Get Haar Wavelet Filter Coefficients
     */
    public static FilterCoefficients getHaarCoefficients() {
        double[] lowPass = {0.7071067811865476, 0.7071067811865476};
        double[] highPass = {-0.7071067811865476, 0.7071067811865476};
        return new FilterCoefficients(lowPass, highPass,
                timeReverse(lowPass), timeReverse(highPass), "haar");
    }

    /**
     * 获取Daubechies小波滤波器系数 / Get Daubechies Wavelet Filter Coefficients
     */
    public static FilterCoefficients getDaubechiesCoefficients(int order) {
        if (order < 1 || order > 10) {
            throw new IllegalArgumentException("Daubechies阶数必须在1-10之间");
        }
        
        double[] lowPass = getDaubechiesLowPass(order);
        double[] highPass = getHighPassFromLowPass(lowPass);

        return new FilterCoefficients(lowPass, highPass,
                timeReverse(lowPass), timeReverse(highPass), "db" + order);
    }

    /**
     * 获取Coiflets小波滤波器系数 / Get Coiflets Wavelet Filter Coefficients
     */
    public static FilterCoefficients getCoifletsCoefficients(int order) {
        if (order < 1 || order > 5) {
            throw new IllegalArgumentException("Coiflets阶数必须在1-5之间");
        }
        
        double[] lowPass = getCoifletsLowPass(order);
        double[] highPass = getHighPassFromLowPass(lowPass);

        return new FilterCoefficients(lowPass, highPass,
                timeReverse(lowPass), timeReverse(highPass), "coif" + order);
    }

    /**
     * 获取双正交小波滤波器系数 / Get Biorthogonal Wavelet Filter Coefficients
     * <p>
     * Ships the four published CDF biorthogonal tables (dec_lo, dec_hi, rec_lo, rec_hi).
     * API order mapping: 1→bior1.1, 2→bior1.3, 3→bior1.5, 4→bior2.2, 5→bior4.4, 6→bior6.8.
     * The recon taps are the true published synthesis tables, not timeReverse(analysis).
     * </p>
     */
    public static FilterCoefficients getBiorthogonalCoefficients(int order) {
        if (order < 1 || order > 6) {
            throw new IllegalArgumentException("Biorthogonal阶数必须在1-6之间");
        }
        return buildBiorthogonal(order);
    }

    /**
     * 获取Symlets小波滤波器系数 / Get Symlets Wavelet Filter Coefficients
     */
    public static FilterCoefficients getSymletsCoefficients(int order) {
        if (order < 2 || order > 20) {
            throw new IllegalArgumentException("Symlets阶数必须在2-20之间");
        }
        
        double[] lowPass = getSymletsLowPass(order);
        double[] highPass = getHighPassFromLowPass(lowPass);

        return new FilterCoefficients(lowPass, highPass,
                timeReverse(lowPass), timeReverse(highPass), "sym" + order);
    }

    /**
     * 获取反向双正交小波滤波器系数 / Get Reverse Biorthogonal Wavelet Filter Coefficients
     * <p>
     * Derived from the fixed biorthogonal bank by swapping analysis↔synthesis roles
     * (wavelib/PyWavelets rbio convention). Verified numerically: the swapped bank
     * achieves perfect reconstruction through the same convDown/upConv phase
     * convention used by {@link #getBiorthogonalCoefficients}.
     * </p>
     */
    public static FilterCoefficients getReverseBiorthogonalCoefficients(int order) {
        if (order < 1 || order > 6) {
            throw new IllegalArgumentException("Reverse Biorthogonal阶数必须在1-6之间");
        }
        FilterCoefficients bior = buildBiorthogonal(order);
        // Swap analysis ↔ synthesis roles (PR-preserving, verified numerically)
        return new FilterCoefficients(
                bior.lowPassRecon.clone(), bior.highPassRecon.clone(),
                bior.lowPass.clone(), bior.highPass.clone(),
                "rbio" + order);
    }

    /**
     * 从低通滤波器系数生成高通滤波器系数 / Generate High-pass Filter from Low-pass Filter
     */
    private static double[] getHighPassFromLowPass(double[] lowPass) {
        int length = lowPass.length;
        double[] highPass = new double[length];

        for (int i = 0; i < length; i++) {
            highPass[i] = Math.pow(-1, i) * lowPass[length - 1 - i];
        }

        return highPass;
    }

    /**
     * 时间反转滤波器抽头 / Time-reverse filter taps
     * <p>
     * WHY: 两通道 QMF 滤波器组中，上采样后的合成卷积使用分析滤波器的<strong>时间反转</strong>。
     * 直接把分析抽头当作合成抽头（lowPassRecon = lowPass）是 item 47 重构滤波器缺陷
     * 在本系数工厂中的遗留——正交族往返重构会失败（Haar 实测误差 ~1.16，时间反转后 ~2e-16）。
     * 同时避免 recon 与 analysis 共享同一数组引用（原地修改会互相污染）。
     * </p>
     * <p>
     * WHY: in a two-channel QMF bank the synthesis convolution after upsampling uses
     * the <strong>time-reversed</strong> analysis taps. Shipping the analysis taps as
     * synthesis taps ({@code lowPassRecon = lowPass}) is the item-47 reconstruction
     * defect left inside this coefficient factory — orthogonal round-trips fail
     * (Haar measured error ~1.16 as shipped, ~2e-16 time-reversed). Also avoids
     * recon and analysis sharing one array reference (in-place edits would alias).
     * </p>
     *
     * @param filter 滤波器抽头 / filter taps
     * @return 时间反转后的新数组 / a new time-reversed array
     */
    private static double[] timeReverse(double[] filter) {
        int length = filter.length;
        double[] reversed = new double[length];
        for (int i = 0; i < length; i++) {
            reversed[i] = filter[length - 1 - i];
        }
        return reversed;
    }

    /**
     * 获取Daubechies低通滤波器系数 / Get Daubechies Low-pass Filter Coefficients
     */
    static double[] getDaubechiesLowPass(int order) {
        switch (order) {
            case 1: // db1 (Haar)
                return new double[]{0.7071067811865476, 0.7071067811865476};
            case 2: // db2
                return new double[]{0.4829629131445341, 0.8365163037378079,
                                   0.2241438680420134, -0.1294095225512604};
            case 3: // db3
                return new double[]{0.3326705529500826, 0.8068915093110926,
                                   0.4598775021184915, -0.1350110200102545,
                                  -0.0854412738820267, 0.0352262918857095};
            case 4: // db4
                return new double[]{0.2303778133088964, 0.7148465705529154,
                                   0.6308807679298587, -0.0279837694168599,
                                  -0.1870348117190931, 0.0308413818355607,
                                   0.0328830116668852, -0.0105974017850690};
            case 5: // db5
                return new double[]{0.1601023979741929, 0.6038292697971895,
                                   0.7243085284377726, 0.1384281459013203,
                                  -0.2422948870663823, -0.0322448695846381,
                                   0.0775714938400459, -0.0062414902127983,
                                  -0.0125807519990820, 0.0033357252854738};
            case 6: // db6
                return new double[]{0.1115407433501095, 0.4946238903984531,
                                   0.7511339080210954, 0.3152503517091982,
                                  -0.2262646939654400, -0.1297668675672625,
                                   0.0975016055873230, 0.0275228655303053,
                                  -0.0315820393174862, 0.0005538422011614,
                                   0.0047772575116975, -0.0010773010853085};
            case 7: // db7
                return new double[]{0.0778520540850079, 0.3965393194819173,
                                   0.7291320908462351, 0.4697822874051931,
                                  -0.1439060039285646, -0.2240361849938747,
                                   0.0713092192668276, 0.0806126091510825,
                                  -0.0380299369350144, -0.0165745416306664,
                                   0.0125509985560992, 0.0004295779729213,
                                  -0.0018016407040476, 0.0003537137999745};
            case 8: // db8
                return new double[]{0.0544158422431041, 0.3128715909143037,
                                   0.6756307362972906, 0.5853546836541903,
                                  -0.0158291052563723, -0.2840155429615534,
                                   0.0004724845739123, 0.1287474266204836,
                                  -0.0173693010018109, -0.0440882539307954,
                                   0.0139810279174001, 0.0087460940474062,
                                  -0.0048703529934518, -0.0003917403733770,
                                   0.0006754494064506, -0.0001174767841248};
            case 9: // db9
                return new double[]{0.0380779473638791, 0.2438346746125885,
                                   0.6048231236901120, 0.6572880780512952,
                                   0.1331973858249884, -0.2932737832791710,
                                  -0.0968407832229776, 0.1485407493381059,
                                   0.0307256814793384, -0.0676328290613305,
                                   0.0002509471148340, 0.0223616621246790,
                                  -0.0047232047577521, -0.0042815036824632,
                                   0.0018476468830564, 0.0002303857615232,
                                  -0.0002519631889427, 0.0000393473203163};
            case 10: // db10
                return new double[]{0.0266700579009498, 0.1881768000776337,
                                   0.5272011889315737, 0.6884590394535876,
                                   0.2811723436605705, -0.2498464243272288,
                                  -0.1959462743772883, 0.1273693403357428,
                                   0.0930573646038119, -0.0713941471663500,
                                  -0.0294575368219493, 0.0332126740593594,
                                   0.0036065535669565, -0.0107331754833017,
                                   0.0013953517470690, 0.0019924052951850,
                                  -0.0006858566949583, -0.0001164668551285,
                                   0.0000935886703202, -0.0000132642028945};
            default:
                throw new UnsupportedOperationException(
                    "Daubechies order " + order + " not supported. Valid orders: 1-10.");
        }
    }

    /**
     * 获取Coiflets低通滤波器系数 / Get Coiflets Low-pass Filter Coefficients
     * <p>
     * Raw tables (sum=1) are scaled by √2 to give the orthonormalized filter (sum=√2).
     * Raw tables cross-checked identical between PyWavelets (wavelets_coeffs.template.h,
     * arrays {@code coif1_}..{@code coif5_}) and wavelib (wavefilt.c, arrays
     * {@code coif1}..{@code coif5}). wavelib applies {@code *= M_SQRT2} at load time.
     * </p>
     */
    private static double[] getCoifletsLowPass(int order) {
        double[] raw = getCoifletsRawCoefficients(order);
        double sqrt2 = Math.sqrt(2.0);
        double[] coeffs = new double[raw.length];
        for (int i = 0; i < raw.length; i++) {
            coeffs[i] = raw[i] * sqrt2;
        }
        return coeffs;
    }

    /**
     * Published coiflet prototype tables (sum = 1, pre-√2 scaling).
     * Source: PyWavelets {@code wavelets_coeffs.template.h} and wavelib {@code wavefilt.c}
     * (two independent implementations, values match to all printed digits).
     */
    private static double[] getCoifletsRawCoefficients(int order) {
        switch (order) {
            case 1:
                return new double[]{
                        -5.1429728470768456e-02, 2.3892972847076850e-01,
                        6.0285945694153691e-01, 2.7214054305846309e-01,
                        -5.1429728470768456e-02, -1.1070271529231544e-02};
            case 2:
                return new double[]{
                        1.1587596738716868e-02, -2.9320137983468564e-02,
                        -4.7639590311008132e-02, 2.7302104653476661e-01,
                        5.7468239385686385e-01, 2.9486719369561919e-01,
                        -5.4085607091711430e-02, -4.2026480460771607e-02,
                        1.6744410163279506e-02, 3.9678836129620121e-03,
                        -1.2892033561406595e-03, -5.0950539910764415e-04};
            case 3:
                return new double[]{
                        -2.6824186709220687e-03, 5.5031267078313851e-03,
                        1.6583560479170346e-02, -4.6507764478726976e-02,
                        -4.3220763560211911e-02, 2.8650333527364746e-01,
                        5.6128525687033004e-01, 3.0298357177282416e-01,
                        -5.0770140754888862e-02, -5.8196250761585530e-02,
                        2.4434094321166956e-02, 1.1229240962037866e-02,
                        -6.3696010110488230e-03, -1.8204589155662423e-03,
                        7.9020510095759399e-04, 3.2966517379318303e-04,
                        -5.0192774553276650e-05, -2.4465734255308131e-05};
            case 4:
                return new double[]{
                        6.3096121143094685e-04, -1.1522251437699735e-03,
                        -5.1945251634703233e-03, 1.1362461483264823e-02,
                        1.8867238569563060e-02, -5.7464241901927185e-02,
                        -3.9652652962449138e-02, 2.9366740501610069e-01,
                        5.5312645503954929e-01, 3.0715730966788570e-01,
                        -4.7112737523895721e-02, -6.8038114678020570e-02,
                        2.7813636958469513e-02, 1.7735831422703084e-02,
                        -1.0756316155087249e-02, -4.0010108449505354e-03,
                        2.6526649135304999e-03, 8.9559392769528436e-04,
                        -4.1650019509417087e-04, -1.8382961671362538e-04,
                        4.4080226615972070e-05, 2.2082846912308330e-05,
                        -2.3049191626765044e-06, -1.2621791799946223e-06};
            case 5:
                return new double[]{
                        -1.4996452283459503e-04, 2.5355275235803347e-04,
                        1.5402867259952224e-03, -2.9410781640356932e-03,
                        -7.1641123494100533e-03, 1.6552183306492888e-02,
                        1.9919017197984321e-02, -6.4998378254723250e-02,
                        -3.6802553474468735e-02, 2.9809590145871918e-01,
                        5.4750827135403672e-01, 3.0970025907842035e-01,
                        -4.3867314828236156e-02, -7.4644420132839712e-02,
                        2.9194692775280737e-02, 2.3104572277066842e-02,
                        -1.3971292686382006e-02, -6.4767497515058618e-03,
                        4.7811167991306576e-03, 1.7193834843855040e-03,
                        -1.1749479344135377e-03, -4.5082224006962363e-04,
                        2.1344579750862917e-04, 9.9246911398735332e-05,
                        -2.9146843886221308e-05, -1.5040317981976859e-05,
                        2.6168096600131182e-06, 1.4575029213551631e-06,
                        -1.1481996499029797e-07, -6.7910606773223555e-08};
            default:
                throw new UnsupportedOperationException(
                        "Coiflets order " + order + " not supported. Valid orders: 1-5.");
        }
    }

    /**
     * Build a biorthogonal CDF filter bank from published prototype tables.
     * <p>
     * Construction (matching wavelib {@code filtcoef} "biorX.Y" branch and
     * PyWavelets {@code discrete_wavelet(BIOR, order)}):
     * <ul>
     *   <li>{@code dec_lo} (analysis low) = {@code reverse(hm)}</li>
     *   <li>{@code rec_lo} (synthesis low) = {@code h} slice</li>
     *   <li>{@code dec_hi} (analysis high): {@code dec_hi[i] = (-1)^(L-1-i) · rec_lo[i]}</li>
     *   <li>{@code rec_hi} (synthesis high): {@code rec_hi[i] = (-1)^i · dec_lo[i]}</li>
     * </ul>
     * These four distinct tables give perfect reconstruction through the
     * convDown/upConv phase convention. Time-reversing analysis to get synthesis
     * (the orthogonal convention) is <strong>not</strong> correct for biorthogonal banks.
     * </p>
     *
     * @param order  API order (1-6), used only for the {@code name} field
     * @param hm     prototype whose time-reversal is the analysis low-pass
     * @param hSlice prototype whose values are the synthesis low-pass (already offset-sliced to length L)
     */
    private static FilterCoefficients buildBiorthogonalFromPrototypes(int order, double[] hm, double[] hSlice) {
        int L = hm.length;
        if (hSlice.length != L) {
            throw new IllegalStateException("bior prototype length mismatch: hm=" + L + " h=" + hSlice.length);
        }
        double[] decLo = timeReverse(hm);
        double[] recLo = hSlice.clone();
        double[] decHi = new double[L];
        double[] recHi = new double[L];
        for (int i = 0; i < L; i++) {
            decHi[i] = (((L - 1 - i) & 1) != 0 ? -1.0 : 1.0) * recLo[i];
            recHi[i] = ((i & 1) != 0 ? -1.0 : 1.0) * decLo[i];
        }
        return new FilterCoefficients(decLo, decHi, recLo, recHi, "bior" + order);
    }

    /**
     * Published CDF biorthogonal prototype tables.
     * Cross-checked identical between PyWavelets ({@code wavelets_coeffs.template.h})
     * and wavelib ({@code wavefilt.c}). The {@code h} arrays carry zero-padding that
     * is essential for the phase convention — do not strip leading/trailing zeros.
     */
    private static FilterCoefficients buildBiorthogonal(int order) {
        switch (order) {
            case 1: // bior1.1
                return buildBiorthogonalFromPrototypes(1,
                        new double[]{0.7071067811865476, 0.7071067811865476},
                        new double[]{0.7071067811865476, 0.7071067811865476});
            case 2: // bior1.3
                return buildBiorthogonalFromPrototypes(2,
                        new double[]{-0.08838834764831844, 0.08838834764831844,
                                0.7071067811865476, 0.7071067811865476,
                                0.08838834764831844, -0.08838834764831844},
                        new double[]{0.0, 0.0,
                                0.7071067811865476, 0.7071067811865476,
                                0.0, 0.0});
            case 3: // bior1.5
                return buildBiorthogonalFromPrototypes(3,
                        new double[]{0.01657281518405971, -0.01657281518405971,
                                -0.12153397801643786, 0.12153397801643786,
                                0.7071067811865476, 0.7071067811865476,
                                0.12153397801643786, -0.12153397801643786,
                                -0.01657281518405971, 0.01657281518405971},
                        new double[]{0.0, 0.0, 0.0, 0.0,
                                0.7071067811865476, 0.7071067811865476,
                                0.0, 0.0, 0.0, 0.0});
            case 4: // bior2.2
                return buildBiorthogonalFromPrototypes(4,
                        new double[]{-0.17677669529663688, 0.35355339059327376,
                                1.0606601717798213, 0.35355339059327376,
                                -0.17677669529663688, 0.0},
                        new double[]{0.0,
                                0.35355339059327376, 0.7071067811865476, 0.35355339059327376,
                                0.0, 0.0});
            case 5: // bior4.4
                return buildBiorthogonalFromPrototypes(5,
                        new double[]{0.03782845550726404, -0.023849465019556843,
                                -0.11062440441843718, 0.37740285561283066,
                                0.85269867900889385, 0.37740285561283066,
                                -0.11062440441843718, -0.023849465019556843,
                                0.03782845550726404, 0.0},
                        new double[]{0.0, -0.064538882628697058,
                                -0.040689417609164058, 0.41809227322161724,
                                0.7884856164055829, 0.41809227322161724,
                                -0.040689417609164058, -0.064538882628697058,
                                0.0, 0.0});
            case 6: // bior6.8
                return buildBiorthogonalFromPrototypes(6,
                        new double[]{0.0019088317364812906, -0.0019142861290887667,
                                -0.016990639867602342, 0.01193456527972926,
                                0.04973290349094079, -0.077263173167204144,
                                -0.09405920349573646, 0.42079628460982682,
                                0.82592299745840225, 0.42079628460982682,
                                -0.09405920349573646, -0.077263173167204144,
                                0.04973290349094079, 0.01193456527972926,
                                -0.016990639867602342, -0.0019142861290887667,
                                0.0019088317364812906, 0.0},
                        new double[]{0.0, 0.0,
                                0.0, 0.014426282505624435,
                                0.014467504896790148, -0.078722001062628819,
                                -0.040367979030339923, 0.41784910915027457,
                                0.75890772945365415, 0.41784910915027457,
                                -0.040367979030339923, -0.078722001062628819,
                                0.014467504896790148, 0.014426282505624435,
                                0.0, 0.0,
                                0.0, 0.0});
            default:
                throw new UnsupportedOperationException(
                        "Biorthogonal order " + order + " not supported. Valid orders: 1-6.");
        }
    }

    /**
     * 获取Symlets低通滤波器系数 / Get Symlets Low-pass Filter Coefficients
     */
    private static double[] getSymletsLowPass(int order) {
        // Symlets是Daubechies小波的对称版本
        // Symlets are symmetric versions of Daubechies wavelets
        double[] daubechies = getDaubechiesLowPass(order);
        
        // 对系数进行对称变换
        // Apply symmetric transformation to coefficients
        int length = daubechies.length;
        double[] symlets = new double[length];
        
        for (int i = 0; i < length; i++) {
            symlets[i] = daubechies[length - 1 - i];
        }
        
        return symlets;
    }

    // (reverse-biorthogonal construction moved into getReverseBiorthogonalCoefficients)

    /**
     * 验证滤波器系数 / Validate Filter Coefficients
     * <p>
     * 检查滤波器系数是否满足小波变换的基本条件。
     * Check if filter coefficients satisfy basic conditions for wavelet transform.
     * </p>
     *
     * @param coeffs 滤波器系数 / Filter coefficients
     * @return 是否有效 / Whether valid
     */
    public static boolean validateFilterCoefficients(FilterCoefficients coeffs) {
        // 检查长度 / Check length
        if (coeffs.lowPass.length != coeffs.highPass.length) {
            return false;
        }
        
        // 检查归一化条件 / Check normalization condition
        double lowPassSum = 0;
        double highPassSum = 0;
        
        for (double coeff : coeffs.lowPass) {
            lowPassSum += coeff;
        }
        for (double coeff : coeffs.highPass) {
            highPassSum += coeff;
        }
        
        // 低通滤波器求和应接近sqrt(2)，高通滤波器求和应接近0
        // Low-pass filter sum should be close to sqrt(2), high-pass filter sum should be close to 0
        return Math.abs(lowPassSum - Math.sqrt(2)) < 0.1 && Math.abs(highPassSum) < 0.1;
    }

    /**
     * 获取滤波器长度 / Get Filter Length
     *
     * @param coeffs 滤波器系数 / Filter coefficients
     * @return 滤波器长度 / Filter length
     */
    public static int getFilterLength(FilterCoefficients coeffs) {
        return coeffs.lowPass.length;
    }

    /**
     * 获取小波族信息 / Get Wavelet Family Information
     *
     * @param family 小波族类型 / Wavelet family type
     * @return 小波族信息 / Wavelet family information
     */
    public static String getWaveletFamilyInfo(WaveletFamily family) {
        switch (family) {
            case HAAR:
                return "Haar小波：最简单的正交小波，具有紧支撑和对称性";
            case DAUBECHIES:
                return "Daubechies小波：具有紧支撑的正交小波，适合信号压缩";
            case COIFLETS:
                return "Coiflets小波：具有消失矩的对称小波，适合信号分析";
            case BIORTHOGONAL:
                return "双正交小波：具有线性相位的非正交小波，适合图像处理";
            case SYMLETS:
                return "Symlets小波：Daubechies小波的对称版本";
            case REVERSE_BIORTHOGONAL:
                return "反向双正交小波：双正交小波的逆序版本";
            default:
                return "未知小波族";
        }
    }
}
