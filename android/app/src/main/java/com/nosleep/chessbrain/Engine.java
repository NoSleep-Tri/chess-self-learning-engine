package com.nosleep.chessbrain;

import android.content.Context;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.FloatBuffer;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

/** Nạp model.onnx (ONNX Runtime) và chạy inference 1 vị trí. */
public final class Engine {

    public static final int PLANES = 20;
    public static final int POLICY_SIZE = 4672;

    public static final class Eval {
        public final float[] logits;
        public final float value;

        Eval(float[] logits, float value) {
            this.logits = logits;
            this.value = value;
        }
    }

    private final OrtEnvironment env;
    private final OrtSession session;

    public Engine(Context ctx) throws Exception {
        this(readAsset(ctx));
    }

    public static byte[] readAsset(Context ctx) throws Exception {
        try (InputStream in = ctx.getAssets().open("model.onnx")) {
            return readAll(in);
        }
    }

    public Engine(byte[] model) throws Exception {
        env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        int threads = Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors()));
        opts.setIntraOpNumThreads(threads);
        session = env.createSession(model, opts);
    }

    private static byte[] readAll(InputStream in) throws Exception {
        ByteArrayOutputStream bos = new ByteArrayOutputStream(4 * 1024 * 1024);
        byte[] buf = new byte[65536];
        int n;
        while ((n = in.read(buf)) > 0) bos.write(buf, 0, n);
        return bos.toByteArray();
    }

    /** Trả về logits 4672 + value [-1,1] (góc nhìn bên đang đi). */
    public Eval eval(Chess state) {
        float[] input = state.encodePlanes();
        try (OnnxTensor t = OnnxTensor.createTensor(env, FloatBuffer.wrap(input),
                new long[]{1, PLANES, 8, 8})) {
            Map<String, OnnxTensor> feed = new HashMap<>();
            feed.put("input", t);
            try (OrtSession.Result res = session.run(feed)) {
                Object lo = res.get(0).getValue();
                float[] logits;
                if (lo instanceof float[][]) logits = ((float[][]) lo)[0];
                else logits = (float[]) lo;
                Object vo = res.get(1).getValue();
                float value;
                if (vo instanceof float[][]) value = ((float[][]) vo)[0][0];
                else value = ((float[]) vo)[0];
                return new Eval(logits, value);
            }
        } catch (Exception e) {
            throw new RuntimeException("ONNX inference failed", e);
        }
    }

    public void close() {
        try { session.close(); } catch (Exception ignored) {}
        try { env.close(); } catch (Exception ignored) {}
    }
}
