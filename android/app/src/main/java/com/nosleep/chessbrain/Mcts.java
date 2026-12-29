package com.nosleep.chessbrain;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

/** MCTS kiểu AlphaZero — port từ brain_template.html nhưng chạy native + ONNX. */
public final class Mcts {

    public static final float CPUCT = 2.0f;

    public interface Listener {
        void onProgress(int done, int target, long elapsedMs, Node root);
    }

    public static final class Node {
        public final Chess state;
        public final Chess.Move move;
        public final Node parent;
        public final float prior;
        public double W;
        public int N;
        public List<Node> children = new ArrayList<>();
        public List<Chess.Move> legal;
        public boolean expanded;
        public boolean terminal;
        public int termVal;

        Node(Chess state, Chess.Move move, float prior, Node parent) {
            this.state = state;
            this.move = move;
            this.prior = prior;
            this.parent = parent;
        }

        public double q() { return N > 0 ? W / N : 0.0; }
    }

    public static final class SearchResult {
        public Chess.Move bestMove;
        public Node root;
        public List<Chess.Move> legal = new ArrayList<>();
        public List<Node> top = new ArrayList<>();
        public int simsDone;
        public long elapsedMs;
        public long evals;
        public boolean canceled;
        public float rootValue;
        public Engine.Eval policyEval; // chỉ dùng cho chế độ Policy
    }

    private static Node select(Node root) {
        Node node = root;
        while (!node.children.isEmpty()) {
            double sqrtN = Math.sqrt(Math.max(1, node.N));
            Node best = null;
            double bestScore = Double.NEGATIVE_INFINITY;
            for (Node ch : node.children) {
                double q = ch.N > 0 ? ch.W / ch.N : 0.0;
                double score = -q + CPUCT * ch.prior * sqrtN / (1.0 + ch.N);
                if (score > bestScore) {
                    bestScore = score;
                    best = ch;
                }
            }
            if (best == null) break;
            node = best;
        }
        return node;
    }

    private static double expand(Node node, Engine engine, long[] evalCounter) {
        if (node.expanded) return node.terminal ? node.termVal : node.q();
        node.expanded = true;
        List<Chess.Move> legal = node.state.legalMoves();
        node.legal = legal;
        if (legal.isEmpty()) {
            node.terminal = true;
            node.termVal = node.state.inCheck() ? -1 : 0;
            return node.termVal;
        }
        if (node.state.half >= 100 || node.state.insufficientMaterial()) {
            node.terminal = true;
            node.termVal = 0;
            return 0;
        }
        Engine.Eval ev = engine.eval(node.state);
        evalCounter[0]++;
        int n = legal.size();
        float[] lg = new float[n];
        float mx = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < n; i++) {
            lg[i] = ev.logits[node.state.moveToIndex(legal.get(i))];
            if (lg[i] > mx) mx = lg[i];
        }
        double sum = 0;
        double[] exps = new double[n];
        for (int i = 0; i < n; i++) {
            exps[i] = Math.exp(lg[i] - mx);
            sum += exps[i];
        }
        if (sum <= 0) {
            for (int i = 0; i < n; i++) exps[i] = 1.0 / n;
            sum = n;
        }
        for (int i = 0; i < n; i++) {
            Chess.Move m = legal.get(i);
            Node ch = new Node(Chess.applyMove(node.state, m), m,
                    (float) (exps[i] / sum), node);
            node.children.add(ch);
        }
        return ev.value;
    }

    public static List<Node> topChildren(Node root, int k) {
        List<Node> list = new ArrayList<>(root.children);
        Collections.sort(list, new Comparator<Node>() {
            @Override public int compare(Node a, Node b) { return Integer.compare(b.N, a.N); }
        });
        if (list.size() > k) return new ArrayList<>(list.subList(0, k));
        return list;
    }

    public static String pv(Node root, int maxLen) {
        StringBuilder sb = new StringBuilder();
        Node node = root;
        for (int i = 0; i < maxLen; i++) {
            Node best = null;
            for (Node ch : node.children) {
                if (best == null || ch.N > best.N) best = ch;
            }
            if (best == null || best.N == 0) break;
            if (sb.length() > 0) sb.append(' ');
            sb.append(best.move.uci());
            node = best;
        }
        return sb.toString();
    }

    /** Policy thuần: 1 lần forward, chọn nước có logit lớn nhất trong các nước hợp lệ. */
    public static SearchResult policySearch(Chess state, Engine engine) {
        long t0 = System.nanoTime();
        SearchResult r = new SearchResult();
        r.legal = state.legalMoves();
        if (r.legal.isEmpty()) return r;
        Engine.Eval ev = engine.eval(state);
        r.policyEval = ev;
        r.evals = 1;
        Chess.Move best = null;
        float bestLg = Float.NEGATIVE_INFINITY;
        for (Chess.Move m : r.legal) {
            float v = ev.logits[state.moveToIndex(m)];
            if (v > bestLg) { bestLg = v; best = m; }
        }
        r.bestMove = best;
        r.rootValue = ev.value;
        r.elapsedMs = (System.nanoTime() - t0) / 1_000_000L;
        return r;
    }

    /**
     * @param simsTarget số lượt mô phỏng tối đa (dùng 1_000_000 khi chạy theo thời gian)
     * @param timeLimitMs 0 = không giới hạn thời gian; >0 = dừng theo thời gian
     */
    public static SearchResult search(Chess state, Engine engine, int simsTarget,
                                      long timeLimitMs, AtomicBoolean cancel, Listener listener) {
        long t0 = System.nanoTime();
        SearchResult res = new SearchResult();
        res.legal = state.legalMoves();
        if (res.legal.isEmpty()) return res;
        Node root = new Node(state, null, 0f, null);
        res.root = root;
        long[] evalCounter = new long[1];
        int done = 0;
        int reportEvery = Math.max(1, Math.min(16, simsTarget / 20));
        long lastReport = System.nanoTime();

        while (done < simsTarget) {
            if (cancel != null && cancel.get()) { res.canceled = true; break; }
            if (timeLimitMs > 0 && (System.nanoTime() - t0) / 1_000_000L >= timeLimitMs) break;
            Node leaf = select(root);
            double value = expand(leaf, engine, evalCounter);
            Node cur = leaf;
            double v = value;
            while (cur != null) {
                cur.W += v;
                cur.N++;
                v = -v;
                cur = cur.parent;
            }
            done++;
            if (listener != null) {
                long now = System.nanoTime();
                boolean last = (done == simsTarget);
                if (done % reportEvery == 0 || last || (now - lastReport) > 150_000_000L) {
                    lastReport = now;
                    listener.onProgress(done, simsTarget, (now - t0) / 1_000_000L, root);
                }
            }
        }

        res.simsDone = done;
        res.evals = evalCounter[0];
        res.elapsedMs = (System.nanoTime() - t0) / 1_000_000L;
        if (done > 0) {
            res.rootValue = (float) (root.W / Math.max(1, root.N));
            Node best = null;
            for (Node ch : root.children) if (best == null || ch.N > best.N) best = ch;
            res.bestMove = best != null ? best.move : res.legal.get(0);
            res.top = topChildren(root, 3);
            if (res.bestMove == null) res.bestMove = res.legal.get(0);
        } else {
            res.bestMove = res.legal.get(0);
        }
        return res;
    }
}
