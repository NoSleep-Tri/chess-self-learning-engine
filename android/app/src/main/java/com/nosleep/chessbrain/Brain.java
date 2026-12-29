package com.nosleep.chessbrain;

import android.content.Context;

/** Engine dùng chung cho MainActivity (cờ local) và ChessComActivity (overlay chess.com). */
public final class Brain {
    private static Engine engine;

    private Brain() {}

    public static synchronized Engine get(Context ctx) throws Exception {
        if (engine == null) {
            engine = new Engine(ctx.getApplicationContext());
        }
        return engine;
    }

    public static synchronized String provider() {
        return engine != null ? engine.provider() : "đang nạp…";
    }
}
