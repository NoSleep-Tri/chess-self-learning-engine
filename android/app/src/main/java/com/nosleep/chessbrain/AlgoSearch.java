package com.nosleep.chessbrain;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * "Mô hình hoạt động như thuật toán": alpha-beta negamax + quiescence +
 * đánh giá vật chất/PST/cấu trúc tốt. Đồng bộ với algo_search.py.
 * Model neural (policy logits) chỉ dùng để sắp thứ tự nước ở root.
 */
public final class AlgoSearch {

    public static final int MATE = 100000;
    public static final int INF = 1000000;

    public static final class Result {
        public Chess.Move bestMove;
        public int score;
        public int nodes;
        public boolean canceled;
        public List<Chess.Move> topMoves = new ArrayList<>();
        public List<Integer> topScores = new ArrayList<>();
    }

    private static final int[] PST_PAWN = table(new int[]{
            0, 0, 0, 0, 0, 0, 0, 0,
            50, 50, 50, 50, 50, 50, 50, 50,
            10, 10, 20, 30, 30, 20, 10, 10,
            5, 5, 10, 25, 25, 10, 5, 5,
            0, 0, 0, 20, 20, 0, 0, 0,
            5, -5, -10, 0, 0, -10, -5, 5,
            5, 10, 10, -20, -20, 10, 10, 5,
            0, 0, 0, 0, 0, 0, 0, 0
    });
    private static final int[] PST_KNIGHT = table(new int[]{
            -50, -40, -30, -30, -30, -30, -40, -50,
            -40, -20, 0, 0, 0, 0, -20, -40,
            -30, 0, 10, 15, 15, 10, 0, -30,
            -30, 5, 15, 20, 20, 15, 5, -30,
            -30, 0, 15, 20, 20, 15, 0, -30,
            -30, 5, 10, 15, 15, 10, 5, -30,
            -40, -20, 0, 5, 5, 0, -20, -40,
            -50, -40, -30, -30, -30, -30, -40, -50
    });
    private static final int[] PST_BISHOP = table(new int[]{
            -20, -10, -10, -10, -10, -10, -10, -20,
            -10, 0, 0, 0, 0, 0, 0, -10,
            -10, 0, 5, 10, 10, 5, 0, -10,
            -10, 5, 5, 10, 10, 5, 5, -10,
            -10, 0, 10, 10, 10, 10, 0, -10,
            -10, 10, 10, 10, 10, 10, 10, -10,
            -10, 5, 0, 0, 0, 0, 5, -10,
            -20, -10, -10, -10, -10, -10, -10, -20
    });
    private static final int[] PST_ROOK = table(new int[]{
            0, 0, 0, 0, 0, 0, 0, 0,
            5, 10, 10, 10, 10, 10, 10, 5,
            -5, 0, 0, 0, 0, 0, 0, -5,
            -5, 0, 0, 0, 0, 0, 0, -5,
            -5, 0, 0, 0, 0, 0, 0, -5,
            -5, 0, 0, 0, 0, 0, 0, -5,
            -5, 0, 0, 0, 0, 0, 0, -5,
            0, 0, 0, 5, 5, 0, 0, 0
    });
    private static final int[] PST_QUEEN = table(new int[]{
            -20, -10, -10, -5, -5, -10, -10, -20,
            -10, 0, 0, 0, 0, 0, 0, -10,
            -10, 0, 5, 5, 5, 5, 0, -10,
            -5, 0, 5, 5, 5, 5, 0, -5,
            0, 0, 5, 5, 5, 5, 0, -5,
            -10, 5, 5, 5, 5, 5, 0, -10,
            -10, 0, 5, 0, 0, 0, 0, -10,
            -20, -10, -10, -5, -5, -10, -10, -20
    });
    private static final int[] PST_KING_MG = table(new int[]{
            -30, -40, -40, -50, -50, -40, -40, -30,
            -30, -40, -40, -50, -50, -40, -40, -30,
            -30, -40, -40, -50, -50, -40, -40, -30,
            -30, -40, -40, -50, -50, -40, -40, -30,
            -20, -30, -30, -40, -40, -30, -30, -20,
            -10, -20, -20, -20, -20, -20, -20, -10,
            20, 20, 0, 0, 0, 0, 20, 20,
            20, 30, 10, 0, 0, 10, 30, 20
    });
    private static final int[] PST_KING_EG = table(new int[]{
            -50, -40, -30, -20, -20, -30, -40, -50,
            -30, -20, -10, 0, 0, -10, -20, -30,
            -30, -10, 20, 30, 30, 20, -10, -30,
            -30, -10, 30, 40, 40, 30, -10, -30,
            -30, -10, 30, 40, 40, 30, -10, -30,
            -30, -10, 20, 30, 30, 20, -10, -30,
            -30, -30, 0, 0, 0, 0, -30, -30,
            -50, -30, -30, -30, -30, -30, -30, -50
    });
    private static final int[] PASSED = {0, 5, 10, 20, 35, 60, 90, 0};

    private static int[] table(int[] rows) {
        int[] out = new int[64];
        for (int r = 0; r < 8; r++) {
            int rankIndex = 7 - r;
            for (int f = 0; f < 8; f++) {
                out[rankIndex * 8 + f] = rows[r * 8 + f];
            }
        }
        return out;
    }

    private static char lower(char c) {
        return (c >= 'A' && c <= 'Z') ? (char) (c + 32) : c;
    }

    private static int pieceValue(char p) {
        switch (lower(p)) {
            case 'p': return 100;
            case 'n': return 320;
            case 'b': return 330;
            case 'r': return 500;
            case 'q': return 900;
            default: return 0;
        }
    }

    private static int promoValue(char p) {
        switch (lower(p)) {
            case 'q': return 900;
            case 'r': return 500;
            case 'b': return 330;
            case 'n': return 320;
            default: return 0;
        }
    }

    public static int evaluateWhite(Chess s) {
        char[] b = s.b;
        int score = 0, phase = 0;
        int[] pawnFilesW = new int[8], pawnFilesB = new int[8];
        int[] pawnsW = new int[16], pawnsB = new int[16];
        int[] rooksW = new int[8], rooksB = new int[8];
        int npW = 0, npB = 0, nrW = 0, nrB = 0;
        int bishopsW = 0, bishopsB = 0;
        int kingW = -1, kingB = -1;

        for (int sq = 0; sq < 64; sq++) {
            char p = b[sq];
            if (p == '.') continue;
            boolean isW = p >= 'A' && p <= 'Z';
            int sign = isW ? 1 : -1;
            int idx = isW ? sq : (sq ^ 56);
            char t = lower(p);
            switch (t) {
                case 'p':
                    score += sign * (100 + PST_PAWN[idx]);
                    int f = sq & 7;
                    if (isW) { pawnFilesW[f]++; pawnsW[npW++] = sq; }
                    else { pawnFilesB[f]++; pawnsB[npB++] = sq; }
                    break;
                case 'n':
                    score += sign * (320 + PST_KNIGHT[idx]);
                    phase += 1;
                    break;
                case 'b':
                    score += sign * (330 + PST_BISHOP[idx]);
                    phase += 1;
                    if (isW) bishopsW++; else bishopsB++;
                    break;
                case 'r':
                    score += sign * (500 + PST_ROOK[idx]);
                    phase += 2;
                    if (isW) rooksW[nrW++] = sq; else rooksB[nrB++] = sq;
                    break;
                case 'q':
                    score += sign * (900 + PST_QUEEN[idx]);
                    phase += 4;
                    break;
                case 'k':
                    if (isW) kingW = sq; else kingB = sq;
                    break;
                default:
                    break;
            }
        }
        phase = Math.min(24, phase);
        if (kingW >= 0) {
            int num = PST_KING_MG[kingW] * phase + PST_KING_EG[kingW] * (24 - phase);
            score += Math.floorDiv(num, 24);
        }
        if (kingB >= 0) {
            int ks = kingB ^ 56;
            int num = PST_KING_MG[ks] * phase + PST_KING_EG[ks] * (24 - phase);
            score -= Math.floorDiv(num, 24);
        }
        if (bishopsW >= 2) score += 30;
        if (bishopsB >= 2) score -= 30;

        for (int i = 0; i < npW; i++) {
            int sq = pawnsW[i];
            int f = sq & 7, r = sq >> 3;
            int left = f > 0 ? pawnFilesW[f - 1] : 0;
            int right = f < 7 ? pawnFilesW[f + 1] : 0;
            if (left == 0 && right == 0) score -= 15;
            boolean passed = true;
            for (int j = 0; j < npB; j++) {
                int esq = pawnsB[j];
                int ef = esq & 7;
                if (Math.abs(ef - f) > 1) continue;
                if ((esq >> 3) > r) { passed = false; break; }
            }
            if (passed) score += PASSED[r];
        }
        for (int i = 0; i < npB; i++) {
            int sq = pawnsB[i];
            int f = sq & 7, r = sq >> 3;
            int left = f > 0 ? pawnFilesB[f - 1] : 0;
            int right = f < 7 ? pawnFilesB[f + 1] : 0;
            if (left == 0 && right == 0) score += 15;
            boolean passed = true;
            for (int j = 0; j < npW; j++) {
                int esq = pawnsW[j];
                int ef = esq & 7;
                if (Math.abs(ef - f) > 1) continue;
                if ((esq >> 3) < r) { passed = false; break; }
            }
            if (passed) score -= PASSED[7 - r];
        }
        for (int f = 0; f < 8; f++) {
            if (pawnFilesW[f] > 1) score -= 12 * (pawnFilesW[f] - 1);
            if (pawnFilesB[f] > 1) score += 12 * (pawnFilesB[f] - 1);
        }
        for (int i = 0; i < nrW; i++) {
            int f = rooksW[i] & 7;
            if (pawnFilesW[f] == 0) score += (pawnFilesB[f] == 0 ? 20 : 10);
        }
        for (int i = 0; i < nrB; i++) {
            int f = rooksB[i] & 7;
            if (pawnFilesB[f] == 0) score -= (pawnFilesW[f] == 0 ? 20 : 10);
        }
        return score;
    }

    public static int evaluate(Chess s) {
        int w = evaluateWhite(s);
        return s.white ? w : -w;
    }

    public static Result search(Chess board, int maxDepth, int qdepth,
                                float[] policyLogits, AtomicBoolean cancel) {
        Result result = new Result();
        List<Chess.Move> rootMoves = board.legalMoves();
        if (rootMoves.isEmpty()) return result;
        if (policyLogits != null) {
            final Chess snapshot = board;
            final float[] lg = policyLogits;
            Collections.sort(rootMoves, new Comparator<Chess.Move>() {
                @Override public int compare(Chess.Move a, Chess.Move b) {
                    return Float.compare(lg[snapshot.moveToIndex(b)],
                            lg[snapshot.moveToIndex(a)]);
                }
            });
        }
        Searcher searcher = new Searcher(qdepth, cancel);
        searcher.rootMoves = rootMoves;
        searcher.maxDepth = maxDepth;
        if (policyLogits == null) searcher.initOrder(board);
        return searcher.run(board, result);
    }

    private static final class Searcher {
        final int qdepth;
        final AtomicBoolean cancel;
        final int[][] history = new int[64][64];
        final int[] killer1 = new int[64];
        final int[] killer2 = new int[64];
        int nodes = 0;
        boolean abort = false;
        int maxDepth = 3;
        List<Chess.Move> rootMoves;

        Searcher(int qdepth, AtomicBoolean cancel) {
            this.qdepth = qdepth;
            this.cancel = cancel;
            java.util.Arrays.fill(killer1, -1);
            java.util.Arrays.fill(killer2, -1);
        }

        void initOrder(Chess board) {
            if (rootMoves.size() > 1) order(board, rootMoves, 0);
        }

        static int moveKey(Chess.Move m) {
            return (m.from << 6) | m.to;
        }

        boolean sameMove(Chess.Move a, Chess.Move b) {
            return a.from == b.from && a.to == b.to && a.promo == b.promo;
        }

        int orderScore(Chess s, Chess.Move m, int ply) {
            boolean capture = Chess.isCaptureMove(s, m);
            if (capture) {
                int victim = m.epCapture ? 100 : pieceValue(s.b[m.to]);
                if (victim == 0) victim = 100;
                int attacker = pieceValue(s.b[m.from]);
                int sc = 1000000 + victim * 10 - attacker;
                if (m.promo != 0) sc += 800000 + promoValue(m.promo);
                return sc;
            }
            if (m.promo != 0) return 900000 + promoValue(m.promo);
            int key = moveKey(m);
            if (ply < 64) {
                if (killer1[ply] == key) return 800002;
                if (killer2[ply] == key) return 800001;
            }
            return history[m.from][m.to];
        }

        void order(Chess s, List<Chess.Move> moves, final int ply) {
            Collections.sort(moves, new Comparator<Chess.Move>() {
                @Override public int compare(Chess.Move a, Chess.Move b) {
                    return Integer.compare(orderScore(s, b, ply),
                            orderScore(s, a, ply));
                }
            });
        }

        void recordCutoff(Chess s, Chess.Move m, int ply, int depth) {
            if (Chess.isCaptureMove(s, m) || m.promo != 0) return;
            if (ply < 64) {
                int key = moveKey(m);
                if (killer1[ply] != key) {
                    killer2[ply] = killer1[ply];
                    killer1[ply] = key;
                }
            }
            int val = history[m.from][m.to] + depth * depth;
            history[m.from][m.to] = Math.min(50000, val);
        }

        int qsearch(Chess s, int alpha, int beta, int ply, int qd) {
            if (abort || (cancel != null && cancel.get())) { abort = true; return 0; }
            nodes++;
            boolean inCheck = s.inCheck();
            if (!inCheck) {
                int stand = evaluate(s);
                if (stand >= beta) return beta;
                if (stand > alpha) alpha = stand;
            }
            if (qd <= 0) {
                if (!inCheck) return alpha;
                return evaluate(s);
            }
            List<Chess.Move> all = s.legalMoves();
            List<Chess.Move> moves = new ArrayList<>();
            if (inCheck) {
                moves.addAll(all);
            } else {
                for (Chess.Move m : all) {
                    if (Chess.isCaptureMove(s, m) || m.promo != 0) moves.add(m);
                }
                if (moves.isEmpty()) return alpha;
            }
            order(s, moves, ply);
            int best = inCheck ? -INF : alpha;
            for (Chess.Move m : moves) {
                Chess child = Chess.applyMove(s, m);
                int score = -qsearch(child, -beta, -alpha, ply + 1, qd - 1);
                if (abort) return 0;
                if (score > best) {
                    best = score;
                    if (score > alpha) {
                        alpha = score;
                        if (alpha >= beta) break;
                    }
                }
            }
            if (best == -INF) return -MATE + ply;
            return best;
        }

        int negamax(Chess s, int depth, int alpha, int beta, int ply) {
            if (abort || (cancel != null && cancel.get())) { abort = true; return 0; }
            nodes++;
            if (s.half >= 100) return 0;
            if (depth <= 0) return qsearch(s, alpha, beta, ply, qdepth);
            List<Chess.Move> moves = s.legalMoves();
            if (moves.isEmpty()) return s.inCheck() ? -MATE + ply : 0;
            order(s, moves, ply);
            int best = -INF;
            for (Chess.Move m : moves) {
                Chess child = Chess.applyMove(s, m);
                int score = -negamax(child, depth - 1, -beta, -alpha, ply + 1);
                if (abort) return 0;
                if (score > best) {
                    best = score;
                    if (score > alpha) {
                        alpha = score;
                        if (alpha >= beta) {
                            recordCutoff(s, m, ply, depth);
                            break;
                        }
                    }
                }
            }
            return best;
        }

        Result run(Chess board, Result result) {
            Chess.Move bestMove = rootMoves.get(0);
            int bestScore = -INF;
            for (int d = 1; d <= maxDepth; d++) {
                int alpha = -INF;
                Chess.Move iterBest = null;
                int iterScore = -INF;
                int count = rootMoves.size();
                int[] scores = new int[count];
                for (int i = 0; i < count; i++) {
                    if (cancel != null && cancel.get()) { abort = true; break; }
                    Chess.Move m = rootMoves.get(i);
                    Chess child = Chess.applyMove(board, m);
                    int score = -negamax(child, d - 1, -INF, -alpha, 1);
                    if (abort) break;
                    scores[i] = score;
                    if (score > iterScore) {
                        iterScore = score;
                        iterBest = m;
                    }
                    if (score > alpha) alpha = score;
                }
                if (abort) {
                    result.canceled = true;
                    break;
                }
                if (iterBest != null) {
                    bestMove = iterBest;
                    bestScore = iterScore;
                    if (d == maxDepth) {
                        Integer[] order = new Integer[count];
                        for (int i = 0; i < count; i++) order[i] = i;
                        final int[] sc = scores;
                        final List<Chess.Move> current = new ArrayList<>(rootMoves);
                        java.util.Arrays.sort(order, new Comparator<Integer>() {
                            @Override public int compare(Integer a, Integer b) {
                                int c = Integer.compare(sc[b], sc[a]);
                                return c != 0 ? c : Integer.compare(a, b);
                            }
                        });
                        for (int i = 0; i < Math.min(3, count); i++) {
                            result.topMoves.add(current.get(order[i]));
                            result.topScores.add(sc[order[i]]);
                        }
                    }
                    // đưa nước tốt nhất lên đầu cho vòng sau
                    int idx = -1;
                    for (int i = 0; i < count; i++) {
                        if (sameMove(rootMoves.get(i), bestMove)) { idx = i; break; }
                    }
                    if (idx > 0) {
                        rootMoves.remove(idx);
                        rootMoves.add(0, bestMove);
                    }
                }
            }
            result.bestMove = bestMove;
            result.score = bestScore;
            result.nodes = nodes;
            return result;
        }
    }
}
