package com.nosleep.chessbrain;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.graphics.Typeface;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.TextUtils;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Spinner;
import android.widget.TextView;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

public final class MainActivity extends Activity {

    private static final String[] MODES = {
            "Thuật toán", "Thuật toán sâu", "Tự sửa", "Tự sửa sâu", "Policy (nhanh)",
            "MCTS 8", "MCTS 16", "MCTS 32", "MCTS 64",
            "MCTS 128", "MCTS 256", "MCTS 512", "MCTS 1 giây", "MCTS 2 giây", "MCTS 5 giây", "MCTS ∞"
    };
    private static final String[] COLORS = {"Cầm Trắng", "Cầm Đen"};

    private Chess state;
    private final List<Chess> history = new ArrayList<>();
    private final List<String> moveLog = new ArrayList<>();
    private Chess.Move lastMove;
    private int selectedSq = -1;
    private List<Chess.Move> selectedMoves = Collections.emptyList();
    private boolean humanWhite = true;
    private boolean aiThinking = false;
    private int aiToken = 0;
    private AtomicBoolean activeCancel = null;

    private Engine engine;
    private ExecutorService aiExec;
    private ExecutorService evalExec;
    private final Handler main = new Handler(Looper.getMainLooper());
    private int evalSeq = 0;

    private BoardView boardView;
    private TextView statusView, evalView, movesView, thinkView, modelInfo;
    private Spinner modeSpinner, colorSpinner;
    private Button newBtn, undoBtn;

    @Override protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        state = Chess.start();
        history.add(state);
        aiExec = Executors.newSingleThreadExecutor();
        evalExec = Executors.newSingleThreadExecutor();
        buildUi();
        render();
        loadEngine();
    }

    private int dp(float v) {
        return (int) TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v,
                getResources().getDisplayMetrics());
    }

    private void buildUi() {
        ScrollView root = new ScrollView(this);
        root.setBackgroundColor(0xFF1E1E24);
        root.setFillViewport(true);

        LinearLayout content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        content.setPadding(dp(12), dp(12), dp(12), dp(12));
        root.addView(content, new ScrollView.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        modelInfo = new TextView(this);
        modelInfo.setText("Chess Brain • đang nạp não AI…");
        modelInfo.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        modelInfo.setTextColor(0xFF9A9AA5);
        content.addView(modelInfo);

        boardView = new BoardView(this);
        LinearLayout.LayoutParams blp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        blp.topMargin = dp(6);
        content.addView(boardView, blp);
        boardView.setTapListener(new BoardView.OnSquareTapListener() {
            @Override public void onSquareTap(int sq) { handleTap(sq); }
        });

        statusView = new TextView(this);
        statusView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16);
        statusView.setTextColor(0xFFEEEEEE);
        statusView.setPadding(0, dp(8), 0, dp(2));
        content.addView(statusView);

        evalView = new TextView(this);
        evalView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        evalView.setTextColor(0xFFBBBBBB);
        evalView.setPadding(0, 0, 0, dp(6));
        evalView.setText("Đánh giá: —");
        content.addView(evalView);

        LinearLayout row1 = new LinearLayout(this);
        row1.setOrientation(LinearLayout.HORIZONTAL);
        row1.setGravity(Gravity.CENTER_VERTICAL);
        content.addView(row1);

        TextView lbl1 = new TextView(this);
        lbl1.setText("AI: ");
        lbl1.setTextColor(0xFFCCCCCC);
        lbl1.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        row1.addView(lbl1);

        modeSpinner = new Spinner(this);
        ArrayAdapter<String> ma = new ArrayAdapter<>(this,
                android.R.layout.simple_spinner_item, MODES);
        ma.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        modeSpinner.setAdapter(ma);
        modeSpinner.setSelection(0); // Thuật toán alpha-beta (mặc định, mạnh + nhanh)
        row1.addView(modeSpinner, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView lbl2 = new TextView(this);
        lbl2.setText("  Bạn: ");
        lbl2.setTextColor(0xFFCCCCCC);
        lbl2.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        row1.addView(lbl2);

        colorSpinner = new Spinner(this);
        ArrayAdapter<String> ca = new ArrayAdapter<>(this,
                android.R.layout.simple_spinner_item, COLORS);
        ca.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        colorSpinner.setAdapter(ca);
        row1.addView(colorSpinner, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        LinearLayout row2 = new LinearLayout(this);
        row2.setOrientation(LinearLayout.HORIZONTAL);
        row2.setPadding(0, dp(4), 0, dp(4));
        content.addView(row2);

        newBtn = new Button(this);
        newBtn.setText("Ván mới");
        newBtn.setEnabled(false);
        newBtn.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { newGame(); }
        });
        row2.addView(newBtn, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        undoBtn = new Button(this);
        undoBtn.setText("Đi lại");
        undoBtn.setEnabled(false);
        undoBtn.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { undo(); }
        });
        row2.addView(undoBtn, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        Button chessComBtn = new Button(this);
        chessComBtn.setText("Chess.com");
        chessComBtn.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) {
                startActivity(new Intent(MainActivity.this, ChessComActivity.class));
            }
        });
        row2.addView(chessComBtn, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        movesView = new TextView(this);
        movesView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        movesView.setTextColor(0xFFC8C8D2);
        movesView.setTypeface(Typeface.MONOSPACE);
        movesView.setPadding(dp(4), dp(4), dp(4), dp(4));
        movesView.setMinHeight(dp(36));
        content.addView(movesView);

        TextView thinkTitle = new TextView(this);
        thinkTitle.setText("Suy luận:");
        thinkTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        thinkTitle.setTextColor(0xFF8FA7FF);
        thinkTitle.setPadding(0, dp(4), 0, dp(2));
        content.addView(thinkTitle);

        ScrollView thinkScroll = new ScrollView(this);
        thinkScroll.setBackgroundColor(0xFF17171C);
        thinkScroll.setPadding(dp(8), dp(8), dp(8), dp(8));
        thinkView = new TextView(this);
        thinkView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        thinkView.setTextColor(0xFFC8C8D2);
        thinkView.setTypeface(Typeface.MONOSPACE);
        thinkScroll.addView(thinkView);
        LinearLayout.LayoutParams tlp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(170));
        content.addView(thinkScroll, tlp);

        setContentView(root);
    }

    private void loadEngine() {
        modelInfo.setText("Chess Brain • đang nạp não AI…");
        new Thread(new Runnable() {
            @Override public void run() {
                try {
                    final Engine e = Brain.get(getApplicationContext());
                    main.post(new Runnable() {
                        @Override public void run() {
                            engine = e;
                            modelInfo.setText("Chess Brain • " + e.provider()
                                    + " • batch 8 • 20 planes • 1.591.499 tham số");
                            render();
                            scheduleEval();
                            List<Chess.Move> legal = state.legalMoves();
                            if (resultText(legal) == null && state.white != humanWhite) scheduleAi();
                        }
                    });
                } catch (final Exception ex) {
                    main.post(new Runnable() {
                        @Override public void run() {
                            modelInfo.setText("Lỗi nạp não AI: " + ex);
                            statusView.setText("Không nạp được model.onnx");
                        }
                    });
                }
            }
        }, "engine-load").start();
    }

    private String resultText(List<Chess.Move> legal) {
        if (legal.isEmpty()) {
            return state.inCheck()
                    ? ("Chiếu hết! " + (state.white ? "Đen" : "Trắng") + " thắng.")
                    : "Hết nước đi — Hòa (pat).";
        }
        if (state.half >= 100) return "Hòa theo luật 50 nước.";
        if (state.insufficientMaterial()) return "Hòa do thiếu quân.";
        String key = state.key();
        int cnt = 0;
        for (Chess h : history) if (h.key().equals(key)) cnt++;
        if (cnt >= 3) return "Hòa do lặp lại thế cờ 3 lần.";
        return null;
    }

    private String evalText(float whiteV, Chess s) {
        String word = whiteV > 0.15f ? "Trắng tốt hơn"
                : (whiteV < -0.15f ? "Đen tốt hơn" : "cân bằng");
        int d = s.materialWhite();
        String mat = d == 0 ? "quân lực cân bằng"
                : ("quân lực: " + (d > 0 ? "Trắng" : "Đen") + " hơn " + Math.abs(d));
        return String.format(Locale.US, "Não chấm (Trắng): %+.2f — %s | %s", whiteV, word, mat);
    }

    private void render() {
        List<Chess.Move> legal = state.legalMoves();
        String over = resultText(legal);
        boardView.setPosition(state, lastMove, selectedSq, selectedMoves, humanWhite);
        if (over != null) {
            statusView.setText("Kết thúc: " + over);
        } else if (engine == null) {
            statusView.setText("Đang nạp não AI…");
        } else if (aiThinking) {
            statusView.setText("AI đang suy nghĩ…");
        } else if (state.white == humanWhite) {
            statusView.setText("Lượt của bạn (" + (humanWhite ? "Trắng" : "Đen")
                    + "): chạm quân rồi chạm ô đích.");
        } else {
            statusView.setText("Lượt của AI…");
        }
        movesView.setText(TextUtils.join("  ", moveLog));
        Object modeObj = modeSpinner == null ? null : modeSpinner.getSelectedItem();
        boolean infiniteMode = modeObj != null && modeObj.toString().indexOf('∞') >= 0;
        if (aiThinking && infiniteMode) {
            undoBtn.setText("Dừng & đi");
            undoBtn.setEnabled(true);
        } else {
            undoBtn.setText("Đi lại");
            undoBtn.setEnabled(engine != null && history.size() > 1 && !aiThinking);
        }
        newBtn.setEnabled(engine != null);
    }

    private List<Chess.Move> movesTo(List<Chess.Move> legal, int from, int to) {
        List<Chess.Move> out = new ArrayList<>();
        for (Chess.Move m : legal) if (m.from == from && m.to == to) out.add(m);
        return out;
    }

    private void handleTap(int sq) {
        if (engine == null || aiThinking) return;
        if (state.white != humanWhite) return;
        List<Chess.Move> legal = state.legalMoves();
        if (resultText(legal) != null) return;

        if (selectedSq >= 0) {
            List<Chess.Move> cand = new ArrayList<>();
            for (Chess.Move m : selectedMoves) if (m.to == sq) cand.add(m);
            if (cand.size() > 1) { showPromoDialog(cand); return; }
            if (cand.size() == 1) { doMove(cand.get(0)); return; }
        }
        char p = state.b[sq];
        if (p != '.' && Chess.isWhitePiece(p) == humanWhite) {
            selectedSq = sq;
            selectedMoves = new ArrayList<>();
            for (Chess.Move m : legal) if (m.from == sq) selectedMoves.add(m);
        } else {
            selectedSq = -1;
            selectedMoves = Collections.emptyList();
        }
        render();
    }

    private void showPromoDialog(final List<Chess.Move> cand) {
        final String[] labels = {"Hậu", "Xe", "Tượng", "Mã"};
        final char[] promos = {'q', 'r', 'b', 'n'};
        AlertDialog.Builder b = new AlertDialog.Builder(this);
        b.setTitle("Phong cấp");
        b.setItems(labels, new android.content.DialogInterface.OnClickListener() {
            @Override public void onClick(android.content.DialogInterface d, int which) {
                char want = promos[which];
                for (Chess.Move m : cand) {
                    if (m.promo == want) { doMove(m); return; }
                }
                doMove(cand.get(0));
            }
        });
        b.show();
    }

    private void doMove(Chess.Move move) {
        state = Chess.applyMove(state, move);
        history.add(state);
        moveLog.add(move.uci());
        lastMove = move;
        selectedSq = -1;
        selectedMoves = Collections.emptyList();
        render();
        scheduleEval();
        List<Chess.Move> legal = state.legalMoves();
        if (resultText(legal) == null && state.white != humanWhite) {
            scheduleAi();
        }
    }

    private static int parseLeadingInt(String s) {
        int v = 0;
        boolean any = false;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c >= '0' && c <= '9') { v = v * 10 + (c - '0'); any = true; }
            else if (any) break;
        }
        return v;
    }

    private String progressLine(int done, int target, long elapsedMs, Mcts.Node root,
                                boolean timed) {
        StringBuilder sb = new StringBuilder();
        boolean unlimited = timed || target >= 1000000;
        sb.append(String.format(Locale.US, "Đang suy luận %d%s lượt (%.1fs)",
                done, unlimited ? "" : "/" + target, elapsedMs / 1000.0));
        List<Mcts.Node> tops = Mcts.topChildren(root, 3);
        if (!tops.isEmpty()) {
            sb.append(" — dẫn đầu: ");
            for (int i = 0; i < tops.size(); i++) {
                Mcts.Node c = tops.get(i);
                if (i > 0) sb.append(" | ");
                sb.append(c.move.uci()).append(' ').append(c.N).append(" lượt (Q ")
                        .append(String.format(Locale.US, "%.2f", c.q())).append(')');
            }
        }
        return sb.toString();
    }

    private String finishThink(Chess snapshot, Mcts.SearchResult res, long elapsedMs,
                               String mode) {
        StringBuilder sb = new StringBuilder();
        if (mode.startsWith("Policy")) {
            Chess.Move m = res.bestMove;
            sb.append(String.format(Locale.US,
                    "Policy thuần: chọn %s (%.1fs) — logit cao nhất trong %d nước hợp lệ.\n",
                    m.uci(), elapsedMs / 1000.0, res.legal.size()));
            if (res.policyEval != null) {
                final Engine.Eval ev = res.policyEval;
                List<Chess.Move> sorted = new ArrayList<>(res.legal);
                Collections.sort(sorted, new Comparator<Chess.Move>() {
                    @Override public int compare(Chess.Move a, Chess.Move b) {
                        return Float.compare(ev.logits[snapshot.moveToIndex(b)],
                                ev.logits[snapshot.moveToIndex(a)]);
                    }
                });
                sb.append("Top: ");
                for (int i = 0; i < Math.min(5, sorted.size()); i++) {
                    if (i > 0) sb.append(", ");
                    sb.append(sorted.get(i).uci()).append(' ')
                            .append(String.format(Locale.US, "%.2f",
                                    ev.logits[snapshot.moveToIndex(sorted.get(i))]));
                }
                sb.append('\n');
            }
            float whiteV = snapshot.white ? res.rootValue : -res.rootValue;
            sb.append(evalText(whiteV, snapshot)).append('\n');
            return sb.toString();
        }
        if (res.refinement) {
            if (res.bestMove != null) {
                sb.append(String.format(Locale.US,
                        "Tự sửa (nháp → phê bình → sửa, sâu %d): chọn %s sau %.2fs — %d vòng, %d nút, điểm %+d cp.\n",
                        res.algoDepth, res.bestMove.uci(), elapsedMs / 1000.0,
                        res.refineRounds, res.algoNodes, Math.round(res.algoScore)));
                for (String line : res.refineTrace) {
                    sb.append("  ").append(line).append('\n');
                }
                if (res.algoTopMoves.size() > 1) {
                    sb.append("Top: ");
                    for (int i = 0; i < res.algoTopMoves.size(); i++) {
                        if (i > 0) sb.append("   ");
                        sb.append(res.algoTopMoves.get(i).uci()).append(" (")
                                .append(res.algoTopScores.get(i)).append(" cp)");
                    }
                    sb.append('\n');
                }
                if (res.canceled) sb.append("[đã dừng]\n");
            }
            float whiteV = snapshot.white ? res.rootValue : -res.rootValue;
            sb.append(evalText(whiteV, snapshot)).append('\n');
            return sb.toString();
        }
        if (res.algorithmic) {
            if (res.bestMove != null) {
                sb.append(String.format(Locale.US,
                        "Thuật toán alpha-beta (sâu %d): chọn %s sau %.2fs — %d nút, điểm %+d cp.\n",
                        res.algoDepth, res.bestMove.uci(), elapsedMs / 1000.0,
                        res.algoNodes, Math.round(res.algoScore)));
                if (res.algoTopMoves.size() > 1) {
                    sb.append("Top: ");
                    for (int i = 0; i < res.algoTopMoves.size(); i++) {
                        if (i > 0) sb.append("   ");
                        sb.append(res.algoTopMoves.get(i).uci()).append(" (")
                                .append(res.algoTopScores.get(i)).append(" cp)");
                    }
                    sb.append('\n');
                }
                if (res.algoPv.length() > 0)
                    sb.append("PV: ").append(res.algoPv).append('\n');
                if (res.canceled) sb.append("[đã dừng]\n");
            }
            float whiteV = snapshot.white ? res.rootValue : -res.rootValue;
            sb.append(evalText(whiteV, snapshot)).append('\n');
            return sb.toString();
        }
        Mcts.Node root = res.root;
        if (root == null) {
            sb.append("Chỉ có 1 nước hợp lệ — đi ngay (không cần MCTS).\n");
            float whiteV = snapshot.white ? res.rootValue : -res.rootValue;
            sb.append(evalText(whiteV, snapshot)).append('\n');
            return sb.toString();
        }
        if (res.bestMove != null) {
            int bestN = 0;
            for (Mcts.Node ch : root.children) {
                if (ch.move.uci().equals(res.bestMove.uci())) { bestN = ch.N; break; }
            }
            int pct = Math.round(100f * bestN / Math.max(1, root.N));
            sb.append(String.format(Locale.US,
                    "Chọn %s sau %.1fs — %d/%d lượt (%d%%)%s\n",
                    res.bestMove.uci(), elapsedMs / 1000.0, bestN, root.N, pct,
                    res.canceled ? " [đã dừng]" : ""));
            if (res.top.size() > 1) {
                sb.append("Đồng viên: ");
                for (int i = 0; i < res.top.size(); i++) {
                    Mcts.Node c = res.top.get(i);
                    if (i > 0) sb.append("   ");
                    sb.append(c.move.uci()).append(" N=").append(c.N).append(" Q=")
                            .append(String.format(Locale.US, "%.2f", c.q()));
                }
                sb.append('\n');
            }
            String pv = Mcts.pv(root, 6);
            if (pv.length() > 0) sb.append("Đường đi dự kiến (PV): ").append(pv).append('\n');
            sb.append(String.format(Locale.US,
                    "Mạng: %d lượt gọi cho %d thế cờ (batch %d) • %.1f ms/lượt gọi\n",
                    res.evals, res.evalPositions, res.batchSize,
                    res.evals > 0 ? elapsedMs / (double) res.evals : 0.0));
        }
        float whiteV = snapshot.white ? res.rootValue : -res.rootValue;
        sb.append(evalText(whiteV, snapshot)).append('\n');
        return sb.toString();
    }

    private void scheduleAi() {
        if (engine == null) return;
        aiThinking = true;
        render();
        final int token = ++aiToken;
        final Chess snapshot = state;
        Object sel = modeSpinner.getSelectedItem();
        final String mode = sel == null ? "Thuật toán" : sel.toString();
        final AtomicBoolean cancel = new AtomicBoolean(false);
        activeCancel = cancel;
        final long t0 = System.currentTimeMillis();
        thinkView.setText("Đang chuẩn bị…");

        aiExec.execute(new Runnable() {
            @Override public void run() {
                try {
                    final Mcts.SearchResult res;
                    if (mode.startsWith("Thuật toán")) {
                        final int depth = mode.contains("sâu") ? 4 : 3;
                        res = Mcts.algorithmSearch(snapshot, engine, depth, cancel);
                    } else if (mode.startsWith("Tự sửa")) {
                        final int depth = mode.contains("sâu") ? 4 : 3;
                        res = Mcts.refinementSearch(snapshot, engine, depth, cancel);
                    } else if (mode.startsWith("Policy")) {
                        res = Mcts.policySearch(snapshot, engine);
                    } else {
                        final int sims;
                        final long timeMs;
                        if (mode.indexOf('∞') >= 0) {
                            sims = Integer.MAX_VALUE;
                            timeMs = 0;
                        } else if (mode.contains("giây")) {
                            timeMs = Math.max(1, parseLeadingInt(mode)) * 1000L;
                            sims = 1000000;
                        } else {
                            int s = parseLeadingInt(mode);
                            sims = s > 0 ? s : 256;
                            timeMs = 0;
                        }
                        res = Mcts.search(snapshot, engine, sims, timeMs, cancel,
                                new Mcts.Listener() {
                                    @Override public void onProgress(int done, int target,
                                                                     long elapsedMs, Mcts.Node root) {
                                        if (token != aiToken) return;
                                        final String line = progressLine(done, target,
                                                elapsedMs, root, timeMs > 0);
                                        main.post(new Runnable() {
                                            @Override public void run() {
                                                if (token == aiToken && aiThinking) {
                                                    thinkView.setText(line);
                                                }
                                            }
                                        });
                                    }
                                });
                    }
                    final long elapsed = System.currentTimeMillis() - t0;
                    main.post(new Runnable() {
                        @Override public void run() {
                            if (token != aiToken) return;
                            aiThinking = false;
                            activeCancel = null;
                            if (res.bestMove == null) {
                                render();
                                return;
                            }
                            thinkView.setText(finishThink(snapshot, res, elapsed, mode));
                            float whiteV = snapshot.white ? res.rootValue : -res.rootValue;
                            evalView.setText(evalText(whiteV, snapshot));
                            doMove(res.bestMove);
                        }
                    });
                } catch (final Exception ex) {
                    main.post(new Runnable() {
                        @Override public void run() {
                            if (token != aiToken) return;
                            aiThinking = false;
                            activeCancel = null;
                            render();
                            statusView.setText("Lỗi AI: " + ex);
                        }
                    });
                }
            }
        });
    }

    private void scheduleEval() {
        if (engine == null) return;
        final int seq = ++evalSeq;
        final Chess snap = state;
        evalExec.execute(new Runnable() {
            @Override public void run() {
                try {
                    Engine.Eval ev = engine.eval(snap);
                    final float whiteV = snap.white ? ev.value : -ev.value;
                    main.post(new Runnable() {
                        @Override public void run() {
                            if (seq != evalSeq) return;
                            evalView.setText(evalText(whiteV, snap));
                        }
                    });
                } catch (Exception ignored) {}
            }
        });
    }

    private void cancelAi() {
        aiToken++;
        if (activeCancel != null) activeCancel.set(true);
        activeCancel = null;
        aiThinking = false;
    }

    private void newGame() {
        cancelAi();
        humanWhite = colorSpinner.getSelectedItemPosition() == 0;
        state = Chess.start();
        history.clear();
        history.add(state);
        moveLog.clear();
        lastMove = null;
        selectedSq = -1;
        selectedMoves = Collections.emptyList();
        thinkView.setText("");
        evalView.setText("Đánh giá: —");
        evalSeq++;
        render();
        scheduleEval();
        if (engine != null && state.white != humanWhite) scheduleAi();
    }

    private void undo() {
        if (engine == null) return;
        if (aiThinking) {
            Object sel = modeSpinner == null ? null : modeSpinner.getSelectedItem();
            boolean infiniteMode = sel != null && sel.toString().indexOf('∞') >= 0;
            if (infiniteMode && activeCancel != null) {
                activeCancel.set(true);
                undoBtn.setEnabled(false);
                statusView.setText("Đang dừng & đi nước tốt nhất…");
            }
            return;
        }
        if (history.size() <= 1) return;
        cancelAi();
        while (history.size() > 1) {
            history.remove(history.size() - 1);
            moveLog.remove(moveLog.size() - 1);
            state = history.get(history.size() - 1);
            if (state.white == humanWhite) break;
        }
        lastMove = null;
        selectedSq = -1;
        selectedMoves = Collections.emptyList();
        thinkView.setText("");
        render();
        scheduleEval();
        if (engine != null && resultText(state.legalMoves()) == null
                && state.white != humanWhite) {
            scheduleAi();
        }
    }

    @Override protected void onDestroy() {
        cancelAi();
        engine = null; // Engine dùng chung trong Brain, không đóng ở đây
        aiExec.shutdownNow();
        evalExec.shutdownNow();
        super.onDestroy();
    }
}
