package com.nosleep.chessbrain;

import android.content.Context;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.FloatBuffer;
import java.util.HashMap;
import java.util.Map;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

/**
 * Nạp model.onnx (batch 1) + model_b8.onnx (batch 8), tự chọn XNNPACK nếu
 * chạy đúng và nhanh hơn CPU, fallback CPU an toàn.
 */
public final class Engine {

    public static final int PLANES = 20;
    public static final int POLICY_SIZE = 4672;
    public static final int BATCH = 8;

    public static final class Eval {
        public final float[] logits;
        public final float value;

        Eval(float[] logits, float value) {
            this.logits = logits;
            this.value = value;
        }
    }

    public static final class BatchResult {
        public final float[][] logits;
        public final float[] values;
        public final int count;
        public final int nnCalls;

        BatchResult(float[][] logits, float[] values, int count, int nnCalls) {
            this.logits = logits;
            this.values = values;
            this.count = count;
            this.nnCalls = nnCalls;
        }
    }

    private final OrtEnvironment env;
    private final OrtSession session1;
    private final OrtSession sessionBatch;
    private final String provider;
    private final int threads;

    public Engine(Context ctx) throws Exception {
        this(readAsset(ctx, "model.onnx"), readAsset(ctx, "model_b8.onnx"));
    }

    public static byte[] readAsset(Context ctx, String name) throws Exception {
        try (InputStream in = ctx.getAssets().open(name)) {
            return readAll(in);
        }
    }

    private static byte[] readAll(InputStream in) throws Exception {
        ByteArrayOutputStream bos = new ByteArrayOutputStream(4 * 1024 * 1024);
        byte[] buf = new byte[65536];
        int n;
        while ((n = in.read(buf)) > 0) bos.write(buf, 0, n);
        return bos.toByteArray();
    }

    public Engine(byte[] model1, byte[] model8) throws Exception {
        env = OrtEnvironment.getEnvironment();
        threads = Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors()));

        OrtSession c1 = null, c8 = null;
        try {
            c1 = open(model1, false);
            c8 = open(model8, false);
        } catch (Exception e) {
            closeQuiet(c1);
            closeQuiet(c8);
            throw e;
        }
        if (!consistent(c1, c8)) {
            closeQuiet(c1);
            closeQuiet(c8);
            throw new IllegalStateException("model.onnx và model_b8.onnx không khớp");
        }

        OrtSession x1 = null, x8 = null;
        boolean useX = false;
        String selected = "CPU (" + threads + " luồng)";
        try {
            x1 = open(model1, true);
            x8 = open(model8, true);
            if (validate(c1, x1) && validateBatch(c8, x8)) {
                long cpuNs = bench(c8);
                long xNs = bench(x8);
                if (xNs > 0 && xNs < cpuNs) {
                    useX = true;
                    selected = "XNNPACK (" + threads + " luồng)";
                }
            }
        } catch (Throwable t) {
            // XNNPACK không có/không dùng được -> fallback CPU
        }

        if (useX) {
            closeQuiet(c1);
            closeQuiet(c8);
            session1 = x1;
            sessionBatch = x8;
        } else {
            closeQuiet(x1);
            closeQuiet(x8);
            session1 = c1;
            sessionBatch = c8;
        }
        provider = selected;
    }

    public String provider() {
        return provider;
    }

    private OrtSession open(byte[] model, boolean xnn) throws Exception {
        OrtSession.SessionOptions o = new OrtSession.SessionOptions();
        try {
            o.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
            if (xnn) {
                // XNNPACK có threadpool riêng; để ORT 1 luồng tránh tranh chấp.
                o.setIntraOpNumThreads(1);
                Map<String, String> xo = new HashMap<>();
                xo.put("intra_op_num_threads", String.valueOf(threads));
                xo.put("inter_op_num_threads", "1");
                o.addXnnpack(xo);
            } else {
                o.setIntraOpNumThreads(threads);
                o.setInterOpNumThreads(1);
            }
            return env.createSession(model, o);
        } finally {
            closeQuiet(o);
        }
    }

    private static void closeQuiet(AutoCloseable c) {
        if (c != null) {
            try { c.close(); } catch (Exception ignored) {}
        }
    }

    private static float[] row(Object o) {
        if (o instanceof float[][]) return ((float[][]) o)[0];
        if (o instanceof float[][][]) return ((float[][][]) o)[0][0];
        return (float[]) o;
    }

    private static float scalar(Object o) {
        if (o instanceof float[][]) return ((float[][]) o)[0][0];
        if (o instanceof float[]) return ((float[]) o)[0];
        throw new IllegalStateException("value shape khong ho tro: " + o.getClass());
    }

    private Eval runSingle(OrtSession s, Chess state) {
        float[] input = state.encodePlanes();
        try (OnnxTensor t = OnnxTensor.createTensor(env, FloatBuffer.wrap(input),
                new long[]{1, PLANES, 8, 8})) {
            Map<String, OnnxTensor> feed = new HashMap<>(2);
            feed.put("input", t);
            try (OrtSession.Result res = s.run(feed)) {
                return new Eval(row(res.get(0).getValue()), scalar(res.get(1).getValue()));
            }
        } catch (Exception e) {
            throw new RuntimeException("ONNX inference loi", e);
        }
    }

    /** Trả về logits 4672 + value [-1,1] (góc nhìn bên đang đi). */
    public Eval eval(Chess state) {
        return runSingle(session1, state);
    }

    private BatchResult runBatchRaw(OrtSession s, Chess[] states, int n) {
        float[] input = new float[BATCH * PLANES * 64];
        int stride = PLANES * 64;
        for (int i = 0; i < BATCH; i++) {
            Chess st = states[i < n ? i : 0];
            st.encodePlanesInto(input, i * stride);
        }
        try (OnnxTensor t = OnnxTensor.createTensor(env, FloatBuffer.wrap(input),
                new long[]{BATCH, PLANES, 8, 8})) {
            Map<String, OnnxTensor> feed = new HashMap<>(2);
            feed.put("input", t);
            try (OrtSession.Result res = s.run(feed)) {
                Object lo = res.get(0).getValue();
                float[][] all;
                if (lo instanceof float[][]) all = (float[][]) lo;
                else if (lo instanceof float[][][]) all = ((float[][][]) lo)[0];
                else throw new IllegalStateException("logits shape la: " + lo.getClass());
                Object vo = res.get(1).getValue();
                float[][] logits = new float[n][];
                float[] values = new float[n];
                if (vo instanceof float[][]) {
                    float[][] vv = (float[][]) vo;
                    for (int i = 0; i < n; i++) {
                        logits[i] = all[i];
                        values[i] = vv[i][0];
                    }
                } else {
                    float[] vv = (float[]) vo;
                    for (int i = 0; i < n; i++) {
                        logits[i] = all[i];
                        values[i] = vv[i];
                    }
                }
                return new BatchResult(logits, values, n, 1);
            }
        } catch (RuntimeException e) {
            throw e;
        } catch (Exception e) {
            throw new RuntimeException("ONNX batch inference loi", e);
        }
    }

    /**
     * Đánh giá tối đa 8 thế cờ trong 1 lần gọi mạng (pad đến 8).
     * n <= 2 dùng model batch-1 cho nhanh (khỏi pad 8).
     */
    public BatchResult evalBatch(Chess[] states, int n) {
        if (n <= 0) throw new IllegalArgumentException("n=" + n);
        if (n > BATCH) throw new IllegalArgumentException("n>" + BATCH);
        if (n <= 2) {
            float[][] logits = new float[n][];
            float[] values = new float[n];
            for (int i = 0; i < n; i++) {
                Eval e = runSingle(session1, states[i]);
                logits[i] = e.logits;
                values[i] = e.value;
            }
            return new BatchResult(logits, values, n, n);
        }
        return runBatchRaw(sessionBatch, states, n);
    }

    private static boolean finite(Eval e) {
        if (!Float.isFinite(e.value)) return false;
        for (float x : e.logits) if (!Float.isFinite(x)) return false;
        return true;
    }

    private static float maxDiff(float[] a, float[] b) {
        float m = 0f;
        int n = Math.min(a.length, b.length);
        for (int i = 0; i < n; i++) {
            float d = Math.abs(a[i] - b[i]);
            if (d > m) m = d;
        }
        return m;
    }

    private static final String[] TEST_FENS = {
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
    };

    private boolean validate(OrtSession cpu, OrtSession test) {
        for (String fen : TEST_FENS) {
            Chess st = Chess.fromFen(fen);
            Eval a = runSingle(cpu, st);
            Eval b = runSingle(test, st);
            if (!finite(a) || !finite(b)) return false;
            if (maxDiff(a.logits, b.logits) > 0.05f) return false;
            if (Math.abs(a.value - b.value) > 0.01f) return false;
        }
        return true;
    }

    private boolean validateBatch(OrtSession cpu, OrtSession test) {
        Chess[] states = new Chess[BATCH];
        for (int i = 0; i < BATCH; i++) {
            states[i] = Chess.fromFen(TEST_FENS[i % TEST_FENS.length]);
        }
        BatchResult a = runBatchRaw(cpu, states, BATCH);
        BatchResult b = runBatchRaw(test, states, BATCH);
        for (int i = 0; i < BATCH; i++) {
            if (!Float.isFinite(a.values[i]) || !Float.isFinite(b.values[i])) return false;
            if (maxDiff(a.logits[i], b.logits[i]) > 0.05f) return false;
            if (Math.abs(a.values[i] - b.values[i]) > 0.01f) return false;
        }
        return true;
    }

    private boolean consistent(OrtSession s1, OrtSession s8) {
        Chess[] states = new Chess[BATCH];
        for (int i = 0; i < BATCH; i++) {
            states[i] = Chess.fromFen(TEST_FENS[i % TEST_FENS.length]);
        }
        BatchResult br = runBatchRaw(s8, states, BATCH);
        for (int i = 0; i < BATCH; i++) {
            Eval e = runSingle(s1, states[i]);
            if (!finite(e)) return false;
            if (maxDiff(e.logits, br.logits[i]) > 1e-3f) return false;
            if (Math.abs(e.value - br.values[i]) > 1e-4f) return false;
        }
        return true;
    }

    private long timeBatch(OrtSession s, float[] input) throws Exception {
        long[] shape = {BATCH, PLANES, 8, 8};
        long t0 = System.nanoTime();
        try (OnnxTensor t = OnnxTensor.createTensor(env, FloatBuffer.wrap(input), shape)) {
            Map<String, OnnxTensor> feed = new HashMap<>(2);
            feed.put("input", t);
            try (OrtSession.Result res = s.run(feed)) {
                res.get(0).getValue();
            }
        }
        return System.nanoTime() - t0;
    }

    private long bench(OrtSession s) throws Exception {
        Chess st = Chess.fromFen(TEST_FENS[0]);
        float[] one = st.encodePlanes();
        float[] input = new float[BATCH * PLANES * 64];
        for (int i = 0; i < BATCH; i++) System.arraycopy(one, 0, input, i * one.length, one.length);
        try {
            timeBatch(s, input);
            timeBatch(s, input);
        } catch (Throwable t) {
            return Long.MAX_VALUE;
        }
        long best = Long.MAX_VALUE;
        for (int r = 0; r < 5; r++) {
            long dt;
            try {
                dt = timeBatch(s, input);
            } catch (Throwable t) {
                return Long.MAX_VALUE;
            }
            if (dt < best) best = dt;
        }
        return best;
    }

    public void close() {
        closeQuiet(session1);
        closeQuiet(sessionBatch);
    }
}
