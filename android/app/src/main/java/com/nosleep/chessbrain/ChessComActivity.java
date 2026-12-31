package com.nosleep.chessbrain;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.Intent;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.TextUtils;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.webkit.CookieManager;
import android.webkit.JavascriptInterface;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.AdapterView;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.Spinner;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Chess.com trong Android WebView + lớp phủ gợi ý của Chess Brain.
 * App đọc FEN từ bàn cờ chess.com, phân tích bằng Engine/MCTS native rồi vẽ
 * mũi tên nước tốt nhất + bảng điểm ngay trên bàn cờ. Không tự động đi quân.
 */
public final class ChessComActivity extends Activity {

    private static final String[] MODES = {
            "Thuật toán", "Thuật toán sâu", "Tự sửa", "Tự sửa sâu", "Policy (nhanh)",
            "MCTS 16", "MCTS 32", "MCTS 64",
            "MCTS 128", "MCTS 256", "MCTS ∞"
    };
    private static final String START_URL = "https://www.chess.com/play/online";

    private WebView webView;
    private TextView statusView;
    private Spinner modeSpinner;
    private Button toggleBtn;

    private Engine engine;
    private final Handler main = new Handler(Looper.getMainLooper());
    private ExecutorService analysisExec;
    private final AtomicBoolean suggestionsOn = new AtomicBoolean(true);
    private final AtomicInteger analysisGen = new AtomicInteger(0);
    private volatile AtomicBoolean activeCancel;
    private volatile boolean destroyed = false;

    private String bridgeToken;
    private String monitorStatus = "Đang tải chess.com…";
    private String latestFen = "";
    private boolean latestComplete = true;
    private String latestPlayer = "";
    private String latestSource = "";
    private boolean latestFlipped = false;

    private int dp(float value) {
        return (int) TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, value,
                getResources().getDisplayMetrics());
    }

    @SuppressLint("SetJavaScriptEnabled")
    @Override protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        bridgeToken = UUID.randomUUID().toString().replace("-", "");
        analysisExec = Executors.newSingleThreadExecutor();
        buildUi();
        configureWebView(savedInstanceState);
        loadEngine();
    }

    private void buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(0xFF121821);

        LinearLayout top = new LinearLayout(this);
        top.setOrientation(LinearLayout.HORIZONTAL);
        top.setGravity(Gravity.CENTER_VERTICAL);
        top.setPadding(dp(6), dp(5), dp(6), dp(3));
        top.setBackgroundColor(0xFF202630);
        root.addView(top);

        Button backBtn = new Button(this);
        backBtn.setText("←");
        backBtn.setContentDescription("Quay lại");
        backBtn.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { finish(); }
        });
        top.addView(backBtn, new LinearLayout.LayoutParams(dp(42), dp(42)));

        modeSpinner = new Spinner(this);
        ArrayAdapter<String> adapter = new ArrayAdapter<>(this,
                android.R.layout.simple_spinner_item, MODES);
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        modeSpinner.setAdapter(adapter);
        modeSpinner.setSelection(0); // Thuật toán alpha-beta — mạnh, nhanh, tự nhận biết thế cờ
        modeSpinner.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
            @Override public void onItemSelected(AdapterView<?> parent, View view, int position, long id) {
                reanalyzeLatest();
            }
            @Override public void onNothingSelected(AdapterView<?> parent) {}
        });
        LinearLayout.LayoutParams modeLp = new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        modeLp.leftMargin = dp(4);
        modeLp.rightMargin = dp(4);
        top.addView(modeSpinner, modeLp);

        toggleBtn = new Button(this);
        toggleBtn.setText("Gợi ý: BẬT");
        toggleBtn.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { toggleSuggestions(); }
        });
        top.addView(toggleBtn, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, dp(42)));

        statusView = new TextView(this);
        statusView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        statusView.setTextColor(0xFFB8C0CC);
        statusView.setPadding(dp(8), dp(3), dp(8), dp(4));
        statusView.setBackgroundColor(0xFF202630);
        statusView.setMaxLines(2);
        statusView.setEllipsize(TextUtils.TruncateAt.END);
        root.addView(statusView);

        webView = new WebView(this);
        webView.setBackgroundColor(Color.rgb(16, 24, 32));
        LinearLayout.LayoutParams webLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f);
        root.addView(webView, webLp);

        setContentView(root);
        updateStatus();
    }

    private void configureWebView(Bundle savedInstanceState) {
        webView.addJavascriptInterface(new Bridge(), "ChessBrainNative");

        WebSettings s = webView.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setDatabaseEnabled(true);
        s.setAllowFileAccess(false);
        s.setAllowContentAccess(false);
        s.setJavaScriptCanOpenWindowsAutomatically(false);
        s.setSupportMultipleWindows(false);
        s.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        s.setLoadsImagesAutomatically(true);
        s.setBuiltInZoomControls(false);
        s.setDisplayZoomControls(false);
        try {
            String ua = s.getUserAgentString();
            if (ua != null) {
                s.setUserAgentString(ua.replace("; wv", "").replace(" Version/4.0", ""));
            }
        } catch (Exception ignored) {}

        try {
            CookieManager cm = CookieManager.getInstance();
            cm.setAcceptCookie(true);
            cm.setAcceptThirdPartyCookies(webView, true);
        } catch (Exception ignored) {}

        webView.setWebChromeClient(new WebChromeClient());
        webView.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                return handleUri(request.getUrl());
            }

            @SuppressWarnings("deprecation")
            @Override public boolean shouldOverrideUrlLoading(WebView view, String url) {
                return handleUri(Uri.parse(url));
            }

            @Override public void onPageStarted(WebView view, String url, android.graphics.Bitmap favicon) {
                analysisGen.incrementAndGet();
                cancelActive();
                latestFen = "";
                monitorStatus = "Đang tải " + shortHost(url) + "…";
                updateStatus();
            }

            @Override public void onPageFinished(WebView view, String url) {
                if (isChessCom(Uri.parse(url))) {
                    injectMonitor();
                } else {
                    monitorStatus = "Trang ngoài chess.com";
                    updateStatus();
                }
            }
        });

        if (savedInstanceState != null) {
            try {
                webView.restoreState(savedInstanceState);
                return;
            } catch (Exception ignored) {}
        }
        webView.loadUrl(START_URL);
    }

    private static String shortHost(String url) {
        try {
            String host = Uri.parse(url).getHost();
            return host == null ? "trang" : host;
        } catch (Exception e) {
            return "trang";
        }
    }

    private static boolean isChessCom(Uri uri) {
        if (uri == null) return false;
        String scheme = uri.getScheme();
        String host = uri.getHost();
        if (scheme == null || !scheme.equalsIgnoreCase("https") || host == null) return false;
        host = host.toLowerCase(Locale.US);
        return host.equals("chess.com") || host.endsWith(".chess.com");
    }

    private boolean handleUri(Uri uri) {
        if (uri == null) return true;
        if (isChessCom(uri)) return false;
        String scheme = uri.getScheme();
        if ("http".equalsIgnoreCase(scheme) || "https".equalsIgnoreCase(scheme)) {
            try {
                startActivity(new Intent(Intent.ACTION_VIEW, uri));
            } catch (Exception ignored) {}
        }
        return true;
    }

    private void injectMonitor() {
        try {
            String script = readAsset("chess_com_monitor.js")
                    .replace("__CB_TOKEN__", bridgeToken);
            webView.evaluateJavascript(script, null);
            monitorStatus = "Đã gắn bộ đọc bàn cờ • chờ thế cờ";
            updateStatus();
        } catch (Exception ex) {
            monitorStatus = "Lỗi nạp bộ đọc bàn cờ: " + ex.getMessage();
            updateStatus();
        }
    }

    private String readAsset(String name) throws Exception {
        try (InputStream in = getAssets().open(name)) {
            ByteArrayOutputStream bos = new ByteArrayOutputStream(32 * 1024);
            byte[] buf = new byte[8192];
            int n;
            while ((n = in.read(buf)) > 0) bos.write(buf, 0, n);
            return new String(bos.toByteArray(), StandardCharsets.UTF_8);
        }
    }

    private void loadEngine() {
        monitorStatus = "Đang nạp AI…";
        updateStatus();
        new Thread(new Runnable() {
            @Override public void run() {
                try {
                    final Engine e = Brain.get(getApplicationContext());
                    main.post(new Runnable() {
                        @Override public void run() {
                            if (destroyed) return;
                            engine = e;
                            updateStatus();
                            if (suggestionsOn.get() && !latestFen.isEmpty()) {
                                requestAnalysis(latestFen, latestComplete);
                            }
                        }
                    });
                } catch (final Exception ex) {
                    main.post(new Runnable() {
                        @Override public void run() {
                            if (destroyed) return;
                            monitorStatus = "Lỗi nạp AI: " + ex;
                            updateStatus();
                        }
                    });
                }
            }
        }, "chesscom-engine").start();
    }

    private String selectedMode() {
        Object item = modeSpinner == null ? null : modeSpinner.getSelectedItem();
        return item == null ? "Thuật toán" : item.toString();
    }

    private void updateStatus() {
        if (statusView == null) return;
        String provider = engine != null ? engine.provider() : "đang nạp AI…";
        String head = "Chess Brain • " + provider + " • " +
                (suggestionsOn.get() ? "gợi ý BẬT" : "gợi ý TẮT");
        statusView.setText(head + "\n" + monitorStatus);
    }

    private void toggleSuggestions() {
        boolean on = !suggestionsOn.get();
        suggestionsOn.set(on);
        if (toggleBtn != null) toggleBtn.setText(on ? "Gợi ý: BẬT" : "Gợi ý: TẮT");
        if (!on) {
            analysisGen.incrementAndGet();
            cancelActive();
            latestFen = "";
            callOverlayClear();
            callMonitorEnabled(false);
            monitorStatus = "Đã tắt gợi ý";
        } else {
            monitorStatus = "Đang đọc lại bàn cờ…";
            callMonitorEnabled(true);
            showOverlayMessage("Đang đọc bàn cờ…");
        }
        updateStatus();
    }

    private void callMonitorEnabled(boolean enabled) {
        if (webView == null) return;
        String js = "window.ChessBrainMonitor && window.ChessBrainMonitor.setEnabled(" +
                (enabled ? "true" : "false") + ");";
        webView.evaluateJavascript(js, null);
    }

    private void cancelActive() {
        AtomicBoolean c = activeCancel;
        if (c != null) c.set(true);
        activeCancel = null;
    }

    private void reanalyzeLatest() {
        if (!suggestionsOn.get() || engine == null || latestFen.isEmpty()) return;
        requestAnalysis(latestFen, latestComplete);
    }

    private void callOverlayDraw(JSONObject payload) {
        if (webView == null || payload == null) return;
        String js = "window.ChessBrainOverlay && window.ChessBrainOverlay.draw(" +
                JSONObject.quote(payload.toString()) + ");";
        webView.evaluateJavascript(js, null);
    }

    private void callOverlayClear() {
        if (webView == null) return;
        webView.evaluateJavascript(
                "window.ChessBrainOverlay && window.ChessBrainOverlay.clear();", null);
    }

    private void showOverlayMessage(String message) {
        try {
            JSONObject o = new JSONObject();
            o.put("message", message);
            String provider = engine != null ? engine.provider() : "đang nạp AI…";
            o.put("info", provider + " • " + selectedMode());
            callOverlayDraw(o);
        } catch (Exception ignored) {}
    }

    private void showOverlayThinking(String fen, boolean complete, String mode) {
        try {
            JSONObject o = new JSONObject();
            o.put("thinking", true);
            o.put("info", (engine != null ? engine.provider() : "đang nạp AI…") + " • " + mode);
            if (!complete) o.put("note", "FEN ước lượng (thiếu quyền nhập thành / en passant)");
            callOverlayDraw(o);
        } catch (Exception ignored) {}
    }

    private static int parseLeadingInt(String s) {
        if (s == null) return 0;
        int v = 0;
        boolean any = false;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c >= '0' && c <= '9') {
                v = v * 10 + (c - '0');
                any = true;
            } else if (any) {
                break;
            }
        }
        return any ? v : 0;
    }

    /** Bên không phải đang đi không thể đang bị chiếu trong thế cờ hợp lệ. */
    private static boolean plausibleTurn(Chess s) {
        if (Chess.findKing(s.b, true) < 0 || Chess.findKing(s.b, false) < 0) {
            return false;
        }
        int oppKing = Chess.findKing(s.b, !s.white);
        return oppKing >= 0 && !Chess.isAttacked(s.b, oppKing, s.white);
    }

    private static String toggleFenTurn(String fen) {
        String[] parts = fen.trim().split("\\s+");
        if (parts.length < 2) return fen;
        parts[1] = "b".equals(parts[1]) ? "w" : "b";
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < parts.length; i++) {
            if (i > 0) sb.append(' ');
            sb.append(parts[i]);
        }
        return sb.toString();
    }

    /** Tự nhận biết lượt đi: nếu FEN không hợp lệ theo lượt, thử lật w/b. */
    private Chess parseAutoTurnFen(String fen, boolean[] corrected) {
        Chess original = null;
        try { original = Chess.fromFen(fen); } catch (Exception ignored) {}
        if (original != null && plausibleTurn(original)) return original;
        String toggledFen = toggleFenTurn(fen);
        Chess toggled = null;
        try { toggled = Chess.fromFen(toggledFen); } catch (Exception ignored) {}
        if (toggled != null && plausibleTurn(toggled)) {
            if (corrected != null) corrected[0] = true;
            return toggled;
        }
        if (original != null
                && Chess.findKing(original.b, true) >= 0
                && Chess.findKing(original.b, false) >= 0) {
            return original;
        }
        return null;
    }

    private static String normalizeColor(String value) {
        if (value == null) return "";
        String v = value.trim().toLowerCase(Locale.US);
        if (v.equals("w") || v.equals("white")) return "w";
        if (v.equals("b") || v.equals("black")) return "b";
        return "";
    }

    private boolean latestUserTurn(Chess st) {
        if ("w".equals(latestPlayer)) return st.white;
        if ("b".equals(latestPlayer)) return !st.white;
        return true;
    }

    private String latestPlayerLabel() {
        if ("w".equals(latestPlayer)) return "Trắng";
        if ("b".equals(latestPlayer)) return "Đen";
        return "?";
    }

    private void requestAnalysis(final String fen, final boolean complete) {
        if (!suggestionsOn.get()) return;
        if (engine == null) {
            latestFen = fen;
            latestComplete = complete;
            showOverlayMessage("Đang nạp AI…");
            return;
        }

        final int gen = analysisGen.incrementAndGet();
        cancelActive();
        final AtomicBoolean cancel = new AtomicBoolean(false);
        activeCancel = cancel;
        final String mode = selectedMode();

        boolean[] turnFixed = new boolean[]{false};
        final Chess st = parseAutoTurnFen(fen, turnFixed);
        if (st == null) {
            showOverlayMessage("FEN không hợp lệ");
            return;
        }
        final String useFen = turnFixed[0] ? toggleFenTurn(fen) : fen;
        if (turnFixed[0]) {
            latestFen = useFen;
            monitorStatus = "Đã tự nhận biết lượt đi • " + (st.white ? "Trắng" : "Đen");
            updateStatus();
        }
        final List<Chess.Move> legal = st.legalMoves();
        if (legal.isEmpty()) {
            try {
                JSONObject o = new JSONObject();
                o.put("message", st.inCheck() ? "Chiếu hết / hết nước" : "Hết nước (hòa)");
                o.put("info", engine.provider() + " • " + mode);
                if (!complete) o.put("note", "FEN ước lượng");
                callOverlayDraw(o);
            } catch (Exception ignored) {}
            monitorStatus = "Ván đã kết thúc";
            updateStatus();
            return;
        }
        if (!latestUserTurn(st)) {
            activeCancel = null;
            try {
                JSONObject o = new JSONObject();
                o.put("message", "Lượt đối thủ (" + (st.white ? "Trắng" : "Đen")
                        + ") — chờ đến lượt bạn (bạn cầm " + latestPlayerLabel() + ")");
                o.put("info", engine.provider() + " • " + mode
                        + (latestFlipped ? " • bàn lật" : "")
                        + (latestSource.isEmpty() ? "" : " • nguồn " + latestSource));
                if (!complete) o.put("note", "FEN ước lượng");
                callOverlayDraw(o);
            } catch (Exception ignored) {}
            monitorStatus = "Lượt đối thủ • chờ bạn (" + latestPlayerLabel() + ")";
            updateStatus();
            return;
        }

        showOverlayThinking(useFen, complete, mode);

        analysisExec.execute(new Runnable() {
            @Override public void run() {
                if (gen != analysisGen.get() || destroyed) return;
                try {
                    final Mcts.SearchResult res;
                    if (mode.startsWith("Thuật toán")) {
                        final int depth = mode.contains("sâu") ? 4 : 3;
                        res = Mcts.algorithmSearch(st, engine, depth, cancel);
                    } else if (mode.startsWith("Tự sửa")) {
                        final int depth = mode.contains("sâu") ? 4 : 3;
                        res = Mcts.refinementSearch(st, engine, depth, cancel);
                    } else if (mode.startsWith("Policy")) {
                        res = Mcts.policySearch(st, engine);
                    } else {
                        final boolean infinite = mode.indexOf('∞') >= 0;
                        final int sims;
                        if (infinite) {
                            sims = Integer.MAX_VALUE;
                        } else {
                            int parsed = parseLeadingInt(mode);
                            sims = parsed > 0 ? parsed : 32;
                        }
                        Mcts.Listener listener = null;
                        if (infinite) {
                            listener = new Mcts.Listener() {
                                @Override public void onProgress(int done, int target,
                                                                 long elapsedMs, Mcts.Node root) {
                                    if (destroyed || gen != analysisGen.get() || !suggestionsOn.get()) return;
                                    try {
                                        final JSONObject progress = buildProgressPayload(
                                                st, root, done, elapsedMs, mode, complete);
                                        if (progress == null) return;
                                        final String bestNow = progress.optString("best", "");
                                        main.post(new Runnable() {
                                            @Override public void run() {
                                                if (destroyed || gen != analysisGen.get()
                                                        || !suggestionsOn.get()) return;
                                                callOverlayDraw(progress);
                                                monitorStatus = "Đang phân tích ∞: " + bestNow
                                                        + " • " + done + " lượt";
                                                updateStatus();
                                            }
                                        });
                                    } catch (Exception ignored) {}
                                }
                            };
                        }
                        res = Mcts.search(st, engine, sims, 0L, cancel, listener);
                    }
                    if (gen != analysisGen.get() || destroyed) return;

                    JSONObject payload = buildPayload(st, res, mode, complete);
                    if (payload == null) return;
                    final String best = payload.optString("best", "");
                    final long ms = res.elapsedMs;

                    main.post(new Runnable() {
                        @Override public void run() {
                            if (destroyed || gen != analysisGen.get() || !suggestionsOn.get()) return;
                            activeCancel = null;
                            callOverlayDraw(payload);
                            monitorStatus = "Gợi ý: " + best + " • " + ms + " ms";
                            updateStatus();
                        }
                    });
                } catch (final Throwable ex) {
                    final String msg = "Lỗi phân tích: " + ex.getMessage();
                    main.post(new Runnable() {
                        @Override public void run() {
                            if (destroyed || gen != analysisGen.get()) return;
                            activeCancel = null;
                            monitorStatus = msg;
                            updateStatus();
                            showOverlayMessage(msg);
                        }
                    });
                }
            }
        });
    }

    private JSONObject buildPayload(final Chess st, Mcts.SearchResult res,
                                    String mode, boolean complete) throws Exception {
        JSONObject o = new JSONObject();
        String best = res.bestMove != null ? res.bestMove.uci() : "";
        o.put("best", best);
        float whiteV = st.white ? res.rootValue : -res.rootValue;
        o.put("eval", String.format(Locale.US, "%+.2f", whiteV));

        JSONArray top = new JSONArray();
        if (res.algorithmic) {
            int n = Math.min(3, res.algoTopMoves.size());
            for (int i = 0; i < n; i++) {
                Chess.Move m = res.algoTopMoves.get(i);
                JSONObject item = new JSONObject();
                item.put("m", m.uci());
                item.put("s", res.algoTopScores.get(i) + " cp");
                top.put(item);
            }
            if (res.algoPv.length() > 0) o.put("pv", res.algoPv);
        } else if (mode.startsWith("Policy") && res.policyEval != null) {
            final Engine.Eval ev = res.policyEval;
            final Chess snapshot = st;
            List<Chess.Move> sorted = new ArrayList<>(res.legal);
            Collections.sort(sorted, new Comparator<Chess.Move>() {
                @Override public int compare(Chess.Move a, Chess.Move b) {
                    return Float.compare(ev.logits[snapshot.moveToIndex(b)],
                            ev.logits[snapshot.moveToIndex(a)]);
                }
            });
            int n = Math.min(3, sorted.size());
            for (int i = 0; i < n; i++) {
                Chess.Move m = sorted.get(i);
                JSONObject item = new JSONObject();
                item.put("m", m.uci());
                item.put("s", String.format(Locale.US, "%.2f",
                        ev.logits[snapshot.moveToIndex(m)]));
                top.put(item);
            }
        } else if (res.root != null) {
            int n = Math.min(3, res.top.size());
            for (int i = 0; i < n; i++) {
                Mcts.Node c = res.top.get(i);
                JSONObject item = new JSONObject();
                item.put("m", c.move.uci());
                item.put("s", c.N + " lk, Q " + String.format(Locale.US, "%.2f", c.q()));
                top.put(item);
            }
            String pv = Mcts.pv(res.root, 8);
            if (pv.length() > 0) o.put("pv", pv);
        } else if (res.bestMove != null) {
            JSONObject item = new JSONObject();
            item.put("m", res.bestMove.uci());
            item.put("s", "chỉ 1 nước hợp lệ");
            top.put(item);
        }
        o.put("top", top);

        StringBuilder info = new StringBuilder();
        info.append(engine.provider()).append(" • ").append(mode);
        info.append(" • ").append(res.elapsedMs).append(" ms");
        if (res.evals > 0) info.append(" • ").append(res.evals).append(" NN");
        if (res.algorithmic) {
            info.append(res.refinement ? " • tự sửa" : " • alpha-beta");
            info.append(" sâu ").append(res.algoDepth)
                .append(" • ").append(res.algoNodes).append(" nút");
            if (res.refinement && res.refineRounds > 0) {
                info.append(" • ").append(res.refineRounds).append(" vòng");
            }
        }
        info.append(st.white ? " • lượt Trắng" : " • lượt Đen");
        info.append(latestUserTurn(st) ? " (bạn)" : " (đối thủ)");
        if (latestFlipped) info.append(" • bàn lật");
        if (!latestSource.isEmpty()) info.append(" • nguồn ").append(latestSource);
        o.put("info", info.toString());
        if (!complete) o.put("note", "FEN ước lượng (thiếu quyền nhập thành / en passant)");
        return o;
    }

    private JSONObject buildProgressPayload(Chess st, Mcts.Node root, int done,
                                            long elapsedMs, String mode,
                                            boolean complete) throws Exception {
        List<Mcts.Node> tops = Mcts.topChildren(root, 3);
        if (tops.isEmpty()) return null;

        JSONObject o = new JSONObject();
        o.put("best", tops.get(0).move.uci());
        float rootV = (float) (root.W / Math.max(1, root.N));
        float whiteV = st.white ? rootV : -rootV;
        o.put("eval", String.format(Locale.US, "%+.2f", whiteV));

        JSONArray top = new JSONArray();
        int n = Math.min(3, tops.size());
        for (int i = 0; i < n; i++) {
            Mcts.Node c = tops.get(i);
            JSONObject item = new JSONObject();
            item.put("m", c.move.uci());
            item.put("s", c.N + " lk, Q " + String.format(Locale.US, "%.2f", c.q()));
            top.put(item);
        }
        o.put("top", top);

        String pv = Mcts.pv(root, 8);
        if (pv.length() > 0) o.put("pv", pv);

        StringBuilder info = new StringBuilder();
        info.append(engine.provider()).append(" • ").append(mode);
        info.append(" • ").append(done).append(" lượt");
        info.append(" • ").append(elapsedMs).append(" ms");
        info.append(st.white ? " • lượt Trắng" : " • lượt Đen");
        info.append(latestUserTurn(st) ? " (bạn)" : " (đối thủ)");
        if (latestFlipped) info.append(" • bàn lật");
        if (!latestSource.isEmpty()) info.append(" • nguồn ").append(latestSource);
        o.put("info", info.toString());
        if (!complete) o.put("note", "FEN ước lượng (thiếu quyền nhập thành / en passant)");
        return o;
    }

    private final class Bridge {
        @JavascriptInterface
        public void onBoardState(final String fen, final boolean complete,
                                 final String player, final boolean flipped,
                                 final String source, String token) {
            if (token == null || !token.equals(bridgeToken)) return;
            if (fen == null) return;
            final String f = fen.trim();
            if (f.isEmpty() || f.length() > 220) return;
            final String p = normalizeColor(player);
            final String src = source == null ? "" : source.trim();
            main.post(new Runnable() {
                @Override public void run() {
                    if (destroyed) return;
                    latestFen = f;
                    latestComplete = complete;
                    latestPlayer = p;
                    latestFlipped = flipped;
                    latestSource = src;
                    if (!suggestionsOn.get()) return;
                    if (engine == null) {
                        monitorStatus = "Đã thấy thế cờ • đang nạp AI…";
                        updateStatus();
                        showOverlayMessage("Đang nạp AI…");
                        return;
                    }
                    requestAnalysis(f, complete);
                }
            });
        }

        @JavascriptInterface
        public void onMonitorStatus(final String message, String token) {
            if (token == null || !token.equals(bridgeToken)) return;
            if (message == null) return;
            final String msg = message.length() > 260 ? message.substring(0, 260) : message;
            main.post(new Runnable() {
                @Override public void run() {
                    if (destroyed) return;
                    monitorStatus = msg;
                    updateStatus();
                }
            });
        }
    }

    @Override protected void onResume() {
        super.onResume();
        if (webView != null) {
            try { webView.onResume(); } catch (Exception ignored) {}
        }
        reanalyzeLatest();
    }

    @Override protected void onPause() {
        analysisGen.incrementAndGet();
        cancelActive();
        if (webView != null) {
            try { webView.onPause(); } catch (Exception ignored) {}
        }
        super.onPause();
    }

    @Override protected void onSaveInstanceState(Bundle outState) {
        if (webView != null) {
            try { webView.saveState(outState); } catch (Exception ignored) {}
        }
        super.onSaveInstanceState(outState);
    }

    @SuppressWarnings("deprecation")
    @Override public void onBackPressed() {
        if (webView != null && webView.canGoBack()) webView.goBack();
        else super.onBackPressed();
    }

    @Override protected void onDestroy() {
        destroyed = true;
        analysisGen.incrementAndGet();
        cancelActive();
        if (analysisExec != null) analysisExec.shutdownNow();
        if (webView != null) {
            try {
                webView.removeJavascriptInterface("ChessBrainNative");
                webView.stopLoading();
                webView.destroy();
            } catch (Exception ignored) {}
            webView = null;
        }
        super.onDestroy();
    }
}
