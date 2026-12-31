package com.nosleep.chessbrain;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * MCTS kiểu AlphaZero — port từ brain_template.html, tối ưu cho Android:
 * - lá lười (chỉ tạo state khi node được mở rộng)
 * - gom batch 8 lá / lần gọi ONNX (virtual loss) để tận dụng XNNPACK/GEMM
 * - mở rộng gốc trước rồi mới chọn batch
 */
public final class Mcts {

    public static final float CPUCT = 2.0f;
    private static final double VIRTUAL_LOSS = 1.0;

    // "Tư duy giữ quân" (đồng bộ config.py): ở root, phạt prior nước để quân
    // bị ăn (SEE safety âm). Mặc định chỉ phạt, không thưởng nước ăn quân.
    public static final boolean MATERIAL_GUARD = true;
    public static final float MATERIAL_GUARD_BETA = 2.0f;
    public static final float MATERIAL_GUARD_POS_SCALE = 0.0f;
    private static final int MATERIAL_GUARD_DEPTH = 4;

    public interface Listener {
        void onProgress(int done, int target, long elapsedMs, Node root);
    }

    public static final class Node {
        public Chess state;
        public final Chess.Move move;
        public final Node parent;
        public final float prior;
        public double W;
        public int N;
        public int vc;          // virtual visits trong batch hiện tại
        public boolean inBatch; // đã có trong batch đang gom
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

        public Chess ensureState() {
            if (state == null && parent != null) {
                state = Chess.applyMove(parent.ensureState(), move);
            }
            return state;
        }
    }

    public static final class SearchResult {
        public Chess.Move bestMove;
        public Node root;
        public List<Chess.Move> legal = new ArrayList<>();
        public List<Node> top = new ArrayList<>();
        public int simsDone;
        public long elapsedMs;
        public long evals;         // số lần gọi mạng (batch call / single eval)
        public long evalPositions; // số thế cờ thực sự đưa vào mạng
        public int batchSize;
        public boolean canceled;
        public float rootValue;
        public Engine.Eval policyEval; // chỉ dùng cho chế độ Policy
        public boolean algorithmic;
        public boolean refinement;
        public int algoDepth;
        public int algoNodes;
        public float algoScore;
        public String algoPv = "";
        public List<Chess.Move> algoTopMoves = new ArrayList<>();
        public List<Integer> algoTopScores = new ArrayList<>();
        public Chess.Move refineDraft;
        public int refineRounds;
        public List<String> refineTrace = new ArrayList<>();
    }

    /** Tự sửa: policy sinh nháp -> phê bình (alpha-beta + SEE) -> sửa dần. */
    public static SearchResult refinementSearch(Chess state, Engine eng,
                                                 int depth, AtomicBoolean cancel) {
        long t0 = System.currentTimeMillis();
        SearchResult res = new SearchResult();
        res.algorithmic = true;
        res.refinement = true;
        res.algoDepth = depth;
        res.legal = state.legalMoves();
        if (res.legal.isEmpty()) {
            res.elapsedMs = System.currentTimeMillis() - t0;
            return res;
        }
        float[] logits = null;
        if (eng != null) {
            try {
                Engine.Eval ev = eng.eval(state);
                res.policyEval = ev;
                res.evals = 1;
                res.evalPositions = 1;
                logits = ev.logits;
            } catch (Throwable ignored) {}
        }
        AlgoSearch.Result ar = AlgoSearch.refine(state, depth, 4, logits, cancel);
        res.bestMove = ar.bestMove;
        res.algoNodes = ar.nodes;
        res.algoScore = ar.score;
        res.algoTopMoves = ar.topMoves;
        res.algoTopScores = ar.topScores;
        res.canceled = ar.canceled;
        res.refineDraft = ar.draftMove;
        res.refineRounds = ar.refineSteps.size();
        res.refineTrace = ar.refineTrace;
        res.rootValue = (float) Math.tanh(ar.score / 400.0);
        res.elapsedMs = System.currentTimeMillis() - t0;
        if (ar.bestMove != null) res.algoPv = ar.bestMove.uci();
        return res;
    }

    /** Tìm kiếm "như thuật toán": alpha-beta + quiescence (model xếp nước root). */
    public static SearchResult algorithmSearch(Chess state, Engine eng,
                                               int depth, AtomicBoolean cancel) {
        long t0 = System.currentTimeMillis();
        SearchResult res = new SearchResult();
        res.algorithmic = true;
        res.algoDepth = depth;
        res.legal = state.legalMoves();
        if (res.legal.isEmpty()) {
            res.elapsedMs = System.currentTimeMillis() - t0;
            return res;
        }
        float[] logits = null;
        if (eng != null) {
            try {
                Engine.Eval ev = eng.eval(state);
                res.policyEval = ev;
                res.evals = 1;
                res.evalPositions = 1;
                logits = ev.logits;
            } catch (Throwable ignored) {}
        }
        AlgoSearch.Result ar = AlgoSearch.search(state, depth, 4, logits, cancel);
        res.bestMove = ar.bestMove;
        res.algoNodes = ar.nodes;
        res.algoScore = ar.score;
        res.algoTopMoves = ar.topMoves;
        res.algoTopScores = ar.topScores;
        res.canceled = ar.canceled;
        res.rootValue = (float) Math.tanh(ar.score / 400.0);
        res.elapsedMs = System.currentTimeMillis() - t0;
        if (ar.bestMove != null) res.algoPv = ar.bestMove.uci();
        return res;
    }

    private static Node selectAndMark(Node root) {
        Node node = root;
        node.vc++;
        while (!node.children.isEmpty()) {
            double sqrtN = Math.sqrt(Math.max(1, node.N + node.vc));
            Node best = null;
            double bestScore = Double.NEGATIVE_INFINITY;
            for (Node ch : node.children) {
                int totalN = ch.N + ch.vc;
                double q = totalN > 0 ? (ch.W + VIRTUAL_LOSS * ch.vc) / totalN : 0.0;
                double score = -q + CPUCT * ch.prior * sqrtN / (1.0 + totalN);
                if (score > bestScore) {
                    bestScore = score;
                    best = ch;
                }
            }
            if (best == null) break;
            node = best;
            node.vc++;
        }
        return node;
    }

    private static void clearVirtual(Node leaf) {
        Node cur = leaf;
        while (cur != null) {
            cur.vc = 0;
            cur = cur.parent;
        }
    }

    private static void addChildren(Node leaf, float[] logits, boolean guardRoot) {
        List<Chess.Move> legal = leaf.legal;
        Chess st = leaf.state;
        int k = legal.size();
        float[] lg = new float[k];
        float mx = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < k; i++) {
            float v = logits[st.moveToIndex(legal.get(i))];
            if (!Float.isFinite(v)) v = 0f;
            if (guardRoot && MATERIAL_GUARD) {
                float saf = Chess.moveSafety(st, legal.get(i), MATERIAL_GUARD_DEPTH);
                if (saf > 6f) saf = 6f;
                else if (saf < -12f) saf = -12f;
                if (saf > 0f) saf *= MATERIAL_GUARD_POS_SCALE;
                v += MATERIAL_GUARD_BETA * saf;
            }
            lg[i] = v;
            if (v > mx) mx = v;
        }
        double[] exps = new double[k];
        double sum = 0;
        for (int i = 0; i < k; i++) {
            exps[i] = Math.exp(lg[i] - mx);
            sum += exps[i];
        }
        if (!(sum > 0) || !Double.isFinite(sum)) {
            for (int i = 0; i < k; i++) exps[i] = 1.0;
            sum = k;
        }
        for (int i = 0; i < k; i++) {
            Node ch = new Node(null, legal.get(i), (float) (exps[i] / sum), leaf);
            leaf.children.add(ch);
        }
    }

    public static List<Node> topChildren(Node root, int k) {
        List<Node> list = new ArrayList<>(root.children);
        Collections.sort(list, new Comparator<Node>() {
            @Override public int compare(Node a, Node b) {
                int c = Integer.compare(b.N, a.N);
                if (c != 0) return c;
                return Float.compare(b.prior, a.prior);
            }
        });
        if (list.size() > k) return new ArrayList<>(list.subList(0, k));
        return list;
    }

    private static Node bestChild(Node root) {
        Node best = null;
        for (Node ch : root.children) {
            if (best == null || ch.N > best.N
                    || (ch.N == best.N && ch.prior > best.prior)) {
                best = ch;
            }
        }
        return best;
    }

    public static String pv(Node root, int maxLen) {
        StringBuilder sb = new StringBuilder();
        Node node = root;
        for (int i = 0; i < maxLen; i++) {
            Node best = null;
            for (Node ch : node.children) {
                if (best == null || ch.N > best.N
                        || (ch.N == best.N && ch.prior > best.prior)) best = ch;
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
        r.evalPositions = 1;
        r.batchSize = 1;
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
        res.batchSize = Engine.BATCH;
        if (res.legal.isEmpty()) return res;

        // Chỉ 1 nước hợp lệ: không cần search, eval 1 lần cho hiển thị.
        if (res.legal.size() == 1) {
            Engine.Eval ev = engine.eval(state);
            res.policyEval = ev;
            res.bestMove = res.legal.get(0);
            res.rootValue = ev.value;
            res.evals = 1;
            res.evalPositions = 1;
            res.elapsedMs = (System.nanoTime() - t0) / 1_000_000L;
            return res;
        }

        // Hòa theo luật 50 nước / thiếu quân: chọn nước đầu, không cần mạng.
        if (state.half >= 100 || state.insufficientMaterial()) {
            res.bestMove = res.legal.get(0);
            res.rootValue = 0f;
            res.elapsedMs = (System.nanoTime() - t0) / 1_000_000L;
            return res;
        }

        Node root = new Node(state, null, 0f, null);
        root.expanded = true;
        root.legal = res.legal;
        res.root = root;

        // Mở rộng gốc trước để batch đầu tiên có nhiều lá khác nhau.
        Engine.Eval rootEv = engine.eval(state);
        addChildren(root, rootEv.logits, true);
        root.W += rootEv.value;
        root.N = 1;
        long evalCalls = 1;
        long evalPositions = 1;
        int done = 1;
        if (simsTarget < 1) simsTarget = 1;

        final int B = Engine.BATCH;
        long lastReport = System.nanoTime();

        while (done < simsTarget) {
            if (cancel != null && cancel.get()) {
                res.canceled = true;
                break;
            }
            if (timeLimitMs > 0
                    && (System.nanoTime() - t0) / 1_000_000L >= timeLimitMs) break;

            int want = Math.min(B, simsTarget - done);
            ArrayList<Node> leaves = new ArrayList<>(want);
            boolean stop = false;
            for (int k = 0; k < want; k++) {
                if (cancel != null && cancel.get()) {
                    res.canceled = true;
                    stop = true;
                    break;
                }
                Node leaf = selectAndMark(root);
                if (leaf.inBatch) {
                    clearVirtual(leaf);
                    break;
                }
                leaf.inBatch = true;
                leaves.add(leaf);
            }
            for (Node leaf : leaves) clearVirtual(leaf);
            if (stop) {
                for (Node leaf : leaves) leaf.inBatch = false;
                break;
            }
            if (leaves.isEmpty()) break;

            int ln = leaves.size();
            double[] vals = new double[ln];
            int[] evalIdx = new int[ln];
            Arrays.fill(evalIdx, -1);
            ArrayList<Node> needEval = new ArrayList<>(ln);

            for (int li = 0; li < ln; li++) {
                Node leaf = leaves.get(li);
                leaf.inBatch = false;
                if (leaf.expanded) {
                    vals[li] = leaf.terminal ? leaf.termVal : 0.0;
                    continue;
                }
                leaf.expanded = true;
                Chess st = leaf.ensureState();
                leaf.legal = st.legalMoves();
                if (leaf.legal.isEmpty()) {
                    leaf.terminal = true;
                    leaf.termVal = st.inCheck() ? -1 : 0;
                    vals[li] = leaf.termVal;
                } else if (st.half >= 100 || st.insufficientMaterial()) {
                    leaf.terminal = true;
                    leaf.termVal = 0;
                    vals[li] = 0.0;
                } else {
                    evalIdx[li] = needEval.size();
                    needEval.add(leaf);
                }
            }

            int ne = needEval.size();
            if (ne > 0) {
                Chess[] states = new Chess[ne];
                for (int i = 0; i < ne; i++) states[i] = needEval.get(i).state;
                Engine.BatchResult br = engine.evalBatch(states, ne);
                evalCalls += br.nnCalls;
                evalPositions += ne;
                for (int li = 0; li < ln; li++) {
                    int ei = evalIdx[li];
                    if (ei < 0) continue;
                    Node leaf = leaves.get(li);
                    addChildren(leaf, br.logits[ei], false);
                    vals[li] = br.values[ei];
                }
            }

            for (int li = 0; li < ln; li++) {
                Node leaf = leaves.get(li);
                double v = vals[li];
                Node cur = leaf;
                while (cur != null) {
                    cur.W += v;
                    cur.N++;
                    v = -v;
                    cur = cur.parent;
                }
            }
            done += ln;

            if (listener != null) {
                long now = System.nanoTime();
                boolean last = done >= simsTarget;
                if (last || (now - lastReport) > 120_000_000L) {
                    lastReport = now;
                    listener.onProgress(done, simsTarget, (now - t0) / 1_000_000L, root);
                }
            }
        }

        res.simsDone = done;
        res.evals = evalCalls;
        res.evalPositions = evalPositions;
        res.elapsedMs = (System.nanoTime() - t0) / 1_000_000L;
        if (done > 0) {
            res.rootValue = (float) (root.W / Math.max(1, root.N));
            Node best = bestChild(root);
            res.bestMove = best != null ? best.move : res.legal.get(0);
            res.top = topChildren(root, 3);
        } else {
            res.bestMove = res.legal.get(0);
        }
        return res;
    }
}
