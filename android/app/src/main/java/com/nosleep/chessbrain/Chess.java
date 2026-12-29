package com.nosleep.chessbrain;

import java.util.ArrayList;
import java.util.List;

/**
 * Luật cờ vua + trạng thái bàn cờ (bản Java rút gọn của chess_game.py / brain_template.html).
 * Bàn cờ: mảng 64 ô, chỉ số = rank * 8 + file (rank 0 = hàng 1 của Trắng),
 * quân Trắng in hoa (PNBRQK), quân Đen in thường (pnbrqk), ô trống '.'.
 */
public final class Chess {

    public static final class Move {
        public final int from, to;
        public final char promo;       // 0 hoặc 'q','r','b','n'
        public final boolean dbl;      // tốt đi 2 ô
        public final boolean epCapture; // ăn tốt qua đường
        public final char castle;      // 0, 'K' hoặc 'Q'

        Move(int from, int to, char promo, boolean dbl, boolean epCapture, char castle) {
            this.from = from;
            this.to = to;
            this.promo = promo;
            this.dbl = dbl;
            this.epCapture = epCapture;
            this.castle = castle;
        }

        public String uci() {
            return sqName(from) + sqName(to) + (promo != 0 ? String.valueOf(promo) : "");
        }

        @Override public String toString() { return uci(); }
    }

    private static final int[][] KNIGHT_D = {
            {1, 2}, {2, 1}, {-1, 2}, {-2, 1},
            {1, -2}, {2, -1}, {-1, -2}, {-2, -1}
    };
    private static final int[][] KING_D = {
            {0, 1}, {0, -1}, {1, 0}, {-1, 0},
            {1, 1}, {1, -1}, {-1, 1}, {-1, -1}
    };
    private static final int[][] DIRS8 = {
            {0, 1}, {0, -1}, {1, 0}, {-1, 0},
            {1, 1}, {1, -1}, {-1, 1}, {-1, -1}
    };
    private static final int[][] ROOK_DIRS = {
            {0, 1}, {0, -1}, {1, 0}, {-1, 0}
    };
    private static final int[][] BISHOP_DIRS = {
            {1, 1}, {1, -1}, {-1, 1}, {-1, -1}
    };
    private static final char[] UNDER_PROMO = {'r', 'b', 'n'};
    private static final char[] PROMO_CHARS = {'q', 'r', 'b', 'n'};
    private static final int[] PIECE_IDX = new int[128];
    static {
        java.util.Arrays.fill(PIECE_IDX, -1);
        PIECE_IDX['P'] = 0; PIECE_IDX['p'] = 0;
        PIECE_IDX['N'] = 1; PIECE_IDX['n'] = 1;
        PIECE_IDX['B'] = 2; PIECE_IDX['b'] = 2;
        PIECE_IDX['R'] = 3; PIECE_IDX['r'] = 3;
        PIECE_IDX['Q'] = 4; PIECE_IDX['q'] = 4;
        PIECE_IDX['K'] = 5; PIECE_IDX['k'] = 5;
    }

    private static char upper(char c) {
        return (c >= 'a' && c <= 'z') ? (char) (c - 32) : c;
    }

    public char[] b;
    public boolean white; // bên đang đi
    public int castle;    // bit 1=K, 2=Q, 4=k, 8=q
    public int ep;        // ô en passant hoặc -1
    public int half;      // halfmove clock

    public Chess(char[] b, boolean white, int castle, int ep, int half) {
        this.b = b;
        this.white = white;
        this.castle = castle;
        this.ep = ep;
        this.half = half;
    }

    public static Chess start() {
        return fromFen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    }

    public static Chess fromFen(String fen) {
        String[] parts = fen.trim().split("\\s+");
        char[] bd = new char[64];
        java.util.Arrays.fill(bd, '.');
        String[] rows = parts[0].split("/");
        for (int i = 0; i < 8 && i < rows.length; i++) {
            int rank = 7 - i;
            int file = 0;
            for (char ch : rows[i].toCharArray()) {
                if (ch >= '1' && ch <= '8') file += (ch - '0');
                else { if (file < 8) bd[rank * 8 + file] = ch; file++; }
            }
        }
        boolean w = parts.length < 2 || !parts[1].equals("b");
        int cr = 0;
        if (parts.length > 2) {
            if (parts[2].indexOf('K') >= 0) cr |= 1;
            if (parts[2].indexOf('Q') >= 0) cr |= 2;
            if (parts[2].indexOf('k') >= 0) cr |= 4;
            if (parts[2].indexOf('q') >= 0) cr |= 8;
        }
        int ep = -1;
        if (parts.length > 3 && !parts[3].equals("-")) {
            int f = parts[3].charAt(0) - 'a';
            int r = parts[3].charAt(1) - '1';
            if (f >= 0 && f < 8 && r >= 0 && r < 8) ep = r * 8 + f;
        }
        int half = 0;
        if (parts.length > 4) {
            try { half = Integer.parseInt(parts[4]); } catch (Exception ignored) {}
        }
        return new Chess(bd, w, cr, ep, half);
    }

    public String toFen() {
        StringBuilder sb = new StringBuilder();
        for (int r = 7; r >= 0; r--) {
            int empty = 0;
            for (int f = 0; f < 8; f++) {
                char p = b[r * 8 + f];
                if (p == '.') empty++;
                else {
                    if (empty > 0) { sb.append(empty); empty = 0; }
                    sb.append(p);
                }
            }
            if (empty > 0) sb.append(empty);
            if (r > 0) sb.append('/');
        }
        sb.append(' ').append(white ? 'w' : 'b').append(' ');
        if (castle == 0) sb.append('-');
        else {
            if ((castle & 1) != 0) sb.append('K');
            if ((castle & 2) != 0) sb.append('Q');
            if ((castle & 4) != 0) sb.append('k');
            if ((castle & 8) != 0) sb.append('q');
        }
        sb.append(' ').append(ep >= 0 ? sqName(ep) : "-").append(' ').append(half).append(" 1");
        return sb.toString();
    }

    public Chess copy() {
        return new Chess(b.clone(), white, castle, ep, half);
    }

    public String key() {
        return new String(b) + (white ? 'w' : 'b') + castle + ',' + ep;
    }

    public static char pieceAt(Chess s, int sq) { return s.b[sq]; }

    public static boolean isWhitePiece(char p) { return p >= 'A' && p <= 'Z'; }

    public static int fileOf(int sq) { return sq & 7; }
    public static int rankOf(int sq) { return sq >> 3; }

    public static String sqName(int sq) {
        return "" + (char) ('a' + (sq & 7)) + (char) ('1' + (sq >> 3));
    }

    private static boolean inB(int f, int r) { return f >= 0 && f < 8 && r >= 0 && r < 8; }

    public static int findKing(char[] bd, boolean white) {
        char k = white ? 'K' : 'k';
        for (int i = 0; i < 64; i++) if (bd[i] == k) return i;
        return -1;
    }

    public static boolean isAttacked(char[] bd, int sq, boolean byWhite) {
        int f = sq & 7, r = sq >> 3;
        int pawnRow = byWhite ? r - 1 : r + 1;
        char pawn = byWhite ? 'P' : 'p';
        for (int df = -1; df <= 1; df += 2) {
            if (inB(f + df, pawnRow) && bd[pawnRow * 8 + f + df] == pawn) return true;
        }
        char knight = byWhite ? 'N' : 'n';
        for (int[] d : KNIGHT_D) {
            int nf = f + d[0], nr = r + d[1];
            if (inB(nf, nr) && bd[nr * 8 + nf] == knight) return true;
        }
        char king = byWhite ? 'K' : 'k';
        for (int[] d : KING_D) {
            int nf = f + d[0], nr = r + d[1];
            if (inB(nf, nr) && bd[nr * 8 + nf] == king) return true;
        }
        if (slideAttack(bd, f, r, ROOK_DIRS,
                byWhite ? 'R' : 'r', byWhite ? 'Q' : 'q')) return true;
        if (slideAttack(bd, f, r, BISHOP_DIRS,
                byWhite ? 'B' : 'b', byWhite ? 'Q' : 'q')) return true;
        return false;
    }

    private static boolean slideAttack(char[] bd, int f, int r, int[][] dirs, char slider, char queen) {
        for (int[] d : dirs) {
            int nf = f + d[0], nr = r + d[1];
            while (inB(nf, nr)) {
                char p = bd[nr * 8 + nf];
                if (p != '.') {
                    if (p == slider || p == queen) return true;
                    break;
                }
                nf += d[0];
                nr += d[1];
            }
        }
        return false;
    }

    public boolean inCheck() {
        int ksq = findKing(b, white);
        return ksq >= 0 && isAttacked(b, ksq, !white);
    }

    private List<Move> genPseudo() {
        List<Move> moves = new ArrayList<>(48);
        boolean w = white;
        for (int sq = 0; sq < 64; sq++) {
            char p = b[sq];
            if (p == '.') continue;
            boolean own = isWhitePiece(p) == w;
            if (!own) continue;
            int f = sq & 7, r = sq >> 3;
            char t = upper(p);
            if (t == 'P') {
                int dir = w ? 1 : -1;
                int startRank = w ? 1 : 6;
                int promoRank = w ? 7 : 0;
                int one = sq + dir * 8;
                if (one >= 0 && one < 64 && b[one] == '.') {
                    if (rankOf(one) == promoRank) {
                        for (char pr : PROMO_CHARS) moves.add(new Move(sq, one, pr, false, false, (char) 0));
                    } else {
                        moves.add(new Move(sq, one, (char) 0, false, false, (char) 0));
                    }
                    int two = sq + dir * 16;
                    if (r == startRank && b[two] == '.')
                        moves.add(new Move(sq, two, (char) 0, true, false, (char) 0));
                }
                for (int df = -1; df <= 1; df += 2) {
                    int nf = f + df, nr = r + dir;
                    if (!inB(nf, nr)) continue;
                    int to = nr * 8 + nf;
                    char q = b[to];
                    boolean enemy = q != '.' && isWhitePiece(q) != w;
                    if (enemy) {
                        if (rankOf(to) == promoRank) {
                            for (char pr : PROMO_CHARS) moves.add(new Move(sq, to, pr, false, false, (char) 0));
                        } else {
                            moves.add(new Move(sq, to, (char) 0, false, false, (char) 0));
                        }
                    } else if (to == ep) {
                        moves.add(new Move(sq, to, (char) 0, false, true, (char) 0));
                    }
                }
            } else if (t == 'N' || t == 'K') {
                int[][] deltas = t == 'N' ? KNIGHT_D : KING_D;
                for (int[] d : deltas) {
                    int nf = f + d[0], nr = r + d[1];
                    if (!inB(nf, nr)) continue;
                    int to = nr * 8 + nf;
                    char q = b[to];
                    if (q == '.' || isWhitePiece(q) != w) moves.add(new Move(sq, to, (char) 0, false, false, (char) 0));
                }
                if (t == 'K') {
                    int home = w ? 0 : 56;
                    boolean enemyWhite = !w;
                    int e = home + 4;
                    if ((castle & (w ? 1 : 4)) != 0
                            && b[home + 7] == (w ? 'R' : 'r')
                            && b[home + 5] == '.' && b[home + 6] == '.'
                            && !isAttacked(b, e, enemyWhite)
                            && !isAttacked(b, home + 5, enemyWhite)
                            && !isAttacked(b, home + 6, enemyWhite)) {
                        moves.add(new Move(e, home + 6, (char) 0, false, false, 'K'));
                    }
                    if ((castle & (w ? 2 : 8)) != 0
                            && b[home] == (w ? 'R' : 'r')
                            && b[home + 3] == '.' && b[home + 2] == '.' && b[home + 1] == '.'
                            && !isAttacked(b, e, enemyWhite)
                            && !isAttacked(b, home + 3, enemyWhite)
                            && !isAttacked(b, home + 2, enemyWhite)) {
                        moves.add(new Move(e, home + 2, (char) 0, false, false, 'Q'));
                    }
                }
            } else {
                int[][] dirs;
                if (t == 'B') dirs = BISHOP_DIRS;
                else if (t == 'R') dirs = ROOK_DIRS;
                else dirs = KING_D;
                for (int[] d : dirs) {
                    int nf = f + d[0], nr = r + d[1];
                    while (inB(nf, nr)) {
                        int to = nr * 8 + nf;
                        char q = b[to];
                        if (q != '.' && isWhitePiece(q) == w) break;
                        moves.add(new Move(sq, to, (char) 0, false, false, (char) 0));
                        if (q != '.') break;
                        nf += d[0];
                        nr += d[1];
                    }
                }
            }
        }
        return moves;
    }

    public static Chess applyMove(Chess s, Move m) {
        char[] bd = s.b.clone();
        boolean w = s.white;
        char moving = bd[m.from];
        int rights = s.castle;
        char captured = bd[m.to];
        if (m.epCapture) {
            int csq = m.to + (w ? -8 : 8);
            captured = bd[csq];
            bd[csq] = '.';
        }
        bd[m.from] = '.';
        bd[m.to] = m.promo != 0 ? (w ? upper(m.promo) : m.promo) : moving;
        if (m.castle != 0) {
            int home = w ? 0 : 56;
            if (m.castle == 'K') { bd[home + 5] = bd[home + 7]; bd[home + 7] = '.'; }
            else { bd[home + 3] = bd[home]; bd[home] = '.'; }
        }
        if (moving == 'K') rights &= ~3;
        if (moving == 'k') rights &= ~12;
        if (m.from == 7) rights &= ~1;
        if (m.from == 0) rights &= ~2;
        if (m.from == 63) rights &= ~4;
        if (m.from == 56) rights &= ~8;
        if (captured == 'R') {
            if (m.to == 7) rights &= ~1;
            if (m.to == 0) rights &= ~2;
        }
        if (captured == 'r') {
            if (m.to == 63) rights &= ~4;
            if (m.to == 56) rights &= ~8;
        }
        boolean isPawn = moving == 'P' || moving == 'p';
        int newEp = m.dbl ? (m.from + m.to) / 2 : -1;
        int newHalf = (isPawn || captured != '.') ? 0 : s.half + 1;
        return new Chess(bd, !w, rights, newEp, newHalf);
    }

    public List<Move> legalMoves() {
        List<Move> pseudo = genPseudo();
        List<Move> out = new ArrayList<>(pseudo.size());
        if (pseudo.isEmpty()) return out;
        boolean w = white;
        char[] scratch = new char[64];
        System.arraycopy(b, 0, scratch, 0, 64);
        int kingSq = findKing(scratch, w);
        char kingCh = w ? 'K' : 'k';
        for (Move m : pseudo) {
            char moving = scratch[m.from];
            int capSq = m.to;
            char captured;
            if (m.epCapture) {
                capSq = m.to + (w ? -8 : 8);
                captured = scratch[capSq];
                scratch[capSq] = '.';
            } else {
                captured = scratch[m.to];
            }
            scratch[m.from] = '.';
            scratch[m.to] = m.promo != 0 ? (w ? upper(m.promo) : m.promo) : moving;
            int rookFrom = -1, rookTo = -1;
            if (m.castle != 0) {
                int home = w ? 0 : 56;
                if (m.castle == 'K') { rookFrom = home + 7; rookTo = home + 5; }
                else { rookFrom = home; rookTo = home + 3; }
                scratch[rookTo] = scratch[rookFrom];
                scratch[rookFrom] = '.';
            }
            int k2 = (moving == kingCh) ? m.to : kingSq;
            boolean ok = k2 >= 0 && !isAttacked(scratch, k2, !w);
            if (rookFrom >= 0) {
                scratch[rookFrom] = scratch[rookTo];
                scratch[rookTo] = '.';
            }
            scratch[m.from] = moving;
            if (m.epCapture) {
                scratch[m.to] = '.';
                scratch[capSq] = captured;
            } else {
                scratch[m.to] = captured;
            }
            if (ok) out.add(m);
        }
        return out;
    }

    public boolean insufficientMaterial() {
        int count = 0;
        boolean onlyBishops = true;
        int bishopColorMask = 0;
        for (int i = 0; i < 64; i++) {
            char p = b[i];
            if (p == '.' || p == 'K' || p == 'k') continue;
            count++;
            char t = upper(p);
            if (t == 'B') {
                bishopColorMask |= 1 << (((i & 7) + (i >> 3)) & 1);
            } else {
                onlyBishops = false;
            }
        }
        if (count == 0) return true;
        if (count == 1) {
            for (int i = 0; i < 64; i++) {
                char p = b[i];
                if (p != '.' && p != 'K' && p != 'k') {
                    char t = upper(p);
                    return t == 'B' || t == 'N';
                }
            }
        }
        if (onlyBishops) {
            // cùng màu ô (mask chỉ có 1 bit)
            return Integer.bitCount(bishopColorMask) == 1;
        }
        return false;
    }

    // ---------------- Policy encoding (8x8x73 = 4672) ----------------
    private static int sign(int x) { return x > 0 ? 1 : (x < 0 ? -1 : 0); }

    public int moveToIndex(Move m) {
        int f = m.from & 7, r = m.from >> 3;
        int df = (m.to & 7) - f, dr = (m.to >> 3) - r;
        char piece = b[m.from];
        boolean w = isWhitePiece(piece);
        int plane;
        if (m.promo != 0 && m.promo != 'q') {
            int udir;
            if (w) udir = (df == 0) ? 1 : (df == 1 ? 2 : 0);
            else udir = (df == 0) ? 1 : (df == -1 ? 2 : 0);
            int pidx = 0;
            for (int i = 0; i < 3; i++) if (UNDER_PROMO[i] == m.promo) { pidx = i; break; }
            plane = 64 + udir * 3 + pidx;
        } else if ((Math.abs(df) == 1 && Math.abs(dr) == 2) || (Math.abs(df) == 2 && Math.abs(dr) == 1)) {
            int kd = -1;
            for (int i = 0; i < KNIGHT_D.length; i++) {
                if (KNIGHT_D[i][0] == df && KNIGHT_D[i][1] == dr) { kd = i; break; }
            }
            plane = 56 + kd;
        } else {
            int di = -1;
            int sdf = sign(df), sdr = sign(dr);
            for (int i = 0; i < DIRS8.length; i++) {
                if (DIRS8[i][0] == sdf && DIRS8[i][1] == sdr) { di = i; break; }
            }
            plane = di * 7 + (Math.max(Math.abs(df), Math.abs(dr)) - 1);
        }
        return m.from * 73 + plane;
    }

    // ---------------- Input planes (20 x 8 x 8, góc nhìn bên đang đi) ----------------
    public void encodePlanesInto(float[] planes, int off) {
        final int PLANES = 20;
        java.util.Arrays.fill(planes, off, off + PLANES * 64, 0f);
        boolean ownWhite = white;
        for (int sq = 0; sq < 64; sq++) {
            char p = b[sq];
            if (p == '.') continue;
            boolean mine = isWhitePiece(p) == ownWhite;
            int idx = PIECE_IDX[p];
            planes[off + ((mine ? idx : 6 + idx) * 64) + sq] = 1f;
        }
        float side = ownWhite ? 1f : 0f;
        float halfV = Math.min(half / 100f, 1f);
        float cK = (castle & 1) != 0 ? 1f : 0f;
        float cQ = (castle & 2) != 0 ? 1f : 0f;
        float ck = (castle & 4) != 0 ? 1f : 0f;
        float cq = (castle & 8) != 0 ? 1f : 0f;
        int p12 = off + 12 * 64, p13 = off + 13 * 64, p14 = off + 14 * 64;
        int p15 = off + 15 * 64, p16 = off + 16 * 64, p17 = off + 17 * 64;
        int p19 = off + 19 * 64;
        for (int i = 0; i < 64; i++) {
            planes[p12 + i] = side;
            planes[p13 + i] = halfV;
            planes[p14 + i] = cK;
            planes[p15 + i] = cQ;
            planes[p16 + i] = ck;
            planes[p17 + i] = cq;
            planes[p19 + i] = side;
        }
        if (ep >= 0 && ep < 64) planes[off + 18 * 64 + ep] = 1f;
    }

    public float[] encodePlanes() {
        float[] planes = new float[20 * 64];
        encodePlanesInto(planes, 0);
        return planes;
    }

    // ---------------- "Tư duy giữ quân": SEE / material safety ----------------
    // Đồng bộ với material_reason.py: giá trị pawn, SEE theo chuỗi ăn-đổi-net.
    public static int seePieceValue(char p) {
        switch (Character.toLowerCase(p)) {
            case 'p': return 1;
            case 'n': case 'b': return 3;
            case 'r': return 5;
            case 'q': return 9;
            case 'k': return 100; // vua không bị ăn thật -> đắt nhất khi chọn quân ăn
            default: return 0;
        }
    }

    public static boolean isCaptureMove(Chess s, Move m) {
        return m.epCapture || (m.to >= 0 && m.to < 64 && s.b[m.to] != '.');
    }

    public static int capturedValue(Chess s, Move m) {
        if (m.epCapture) return 1;
        char c = s.b[m.to];
        if (c == '.') return 0;
        char t = Character.toLowerCase(c);
        switch (t) {
            case 'p': return 1;
            case 'n': case 'b': return 3;
            case 'r': return 5;
            case 'q': return 9;
            default: return 0;
        }
    }

    /**
     * SEE nhanh cho nước ăn `m` của bên đang đi (pawn units), đồng bộ
     * material_reason.see_fast. Dùng attackersMask + đệ quy chọn quân rẻ nhất.
     */
    private static int seeRecMask(char[] bd, boolean sideWhite, int onSqValue,
                                  long attW, long attB, int depth) {
        long mask = sideWhite ? attW : attB;
        if (mask == 0L || depth <= 0) return 0;
        int bestSq = -1, bestV = Integer.MAX_VALUE;
        long m = mask;
        while (m != 0L) {
            int sq = Long.numberOfTrailingZeros(m);
            m &= m - 1;
            int v = seePieceValue(bd[sq]);
            if (v < bestV) { bestV = v; bestSq = sq; }
        }
        long bit = 1L << bestSq;
        if (sideWhite) attW &= ~bit; else attB &= ~bit;
        int oppNet = seeRecMask(bd, !sideWhite, bestV, attW, attB, depth - 1);
        return Math.max(0, onSqValue - oppNet);
    }

    public static long attackersMask(char[] bd, int sq, boolean byWhite) {
        long mask = 0L;
        int f = sq & 7, r = sq >> 3;
        int pr = byWhite ? r - 1 : r + 1;
        char pawn = byWhite ? 'P' : 'p';
        if (pr >= 0 && pr < 8) {
            if (f > 0 && bd[pr * 8 + f - 1] == pawn) mask |= 1L << (pr * 8 + f - 1);
            if (f < 7 && bd[pr * 8 + f + 1] == pawn) mask |= 1L << (pr * 8 + f + 1);
        }
        char knight = byWhite ? 'N' : 'n';
        for (int[] d : KNIGHT_D) {
            int nf = f + d[0], nr = r + d[1];
            if (inB(nf, nr) && bd[nr * 8 + nf] == knight) mask |= 1L << (nr * 8 + nf);
        }
        char king = byWhite ? 'K' : 'k';
        for (int[] d : KING_D) {
            int nf = f + d[0], nr = r + d[1];
            if (inB(nf, nr) && bd[nr * 8 + nf] == king) mask |= 1L << (nr * 8 + nf);
        }
        char rook = byWhite ? 'R' : 'r';
        char bishop = byWhite ? 'B' : 'b';
        char queen = byWhite ? 'Q' : 'q';
        for (int[] d : ROOK_DIRS) {
            int nf = f + d[0], nr = r + d[1];
            while (inB(nf, nr)) {
                char p = bd[nr * 8 + nf];
                if (p != '.') {
                    if (p == rook || p == queen) mask |= 1L << (nr * 8 + nf);
                    break;
                }
                nf += d[0]; nr += d[1];
            }
        }
        for (int[] d : BISHOP_DIRS) {
            int nf = f + d[0], nr = r + d[1];
            while (inB(nf, nr)) {
                char p = bd[nr * 8 + nf];
                if (p != '.') {
                    if (p == bishop || p == queen) mask |= 1L << (nr * 8 + nf);
                    break;
                }
                nf += d[0]; nr += d[1];
            }
        }
        return mask;
    }

    public static int seeFast(Chess s, Move m, int maxDepth) {
        if (!isCaptureMove(s, m)) return 0;
        int victim = capturedValue(s, m);
        char mover = s.b[m.from];
        int moverVal = seePieceValue(mover);
        long attW = attackersMask(s.b, m.to, true);
        long attB = attackersMask(s.b, m.to, false);
        long bit = 1L << m.from;
        if (s.white) attW &= ~bit; else attB &= ~bit;
        int oppNet = seeRecMask(s.b, !s.white, moverVal, attW, attB, maxDepth - 1);
        return victim - oppNet;
    }

    public int bestCaptureGain(int maxDepth) {
        int best = 0;
        List<Move> moves = legalMoves();
        for (Move m : moves) {
            if (!isCaptureMove(this, m)) continue;
            int g = seeFast(this, m, maxDepth);
            if (g > best) best = g;
        }
        return best;
    }

    /**
     * Điểm "tư duy giữ quân" của nước `m` (pawn units):
     * vật chất ăn được ngay - vật chất tối đa đối phương ăn lại (SEE).
     */
    public static float moveSafety(Chess s, Move m, int maxDepth) {
        int ownRaw = capturedValue(s, m);
        Chess after = applyMove(s, m);
        List<Move> oppMoves = after.legalMoves();
        if (oppMoves.isEmpty()) {
            return after.inCheck() ? 100.0f : 0.0f;
        }
        if (after.insufficientMaterial()) return 0.0f;
        int oppGain = 0;
        for (Move om : oppMoves) {
            if (!isCaptureMove(after, om)) continue;
            int g = seeFast(after, om, maxDepth);
            if (g > oppGain) oppGain = g;
        }
        return (float) (ownRaw - oppGain);
    }

    public int materialWhite() {
        int d = 0;
        for (char p : b) {
            if (p == '.') continue;
            int v;
            switch (Character.toLowerCase(p)) {
                case 'p': v = 1; break;
                case 'n': case 'b': v = 3; break;
                case 'r': v = 5; break;
                case 'q': v = 9; break;
                default: v = 0;
            }
            d += isWhitePiece(p) ? v : -v;
        }
        return d;
    }
}
