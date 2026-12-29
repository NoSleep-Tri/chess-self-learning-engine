package com.nosleep.chessbrain;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Typeface;
import android.view.MotionEvent;
import android.view.View;

import java.util.Collections;
import java.util.List;

/** Vẽ bàn cờ + quân cờ + gợi ý nước đi; nhận chạm ô. */
public final class BoardView extends View {

    public interface OnSquareTapListener { void onSquareTap(int sq); }

    private Chess state;
    private Chess.Move lastMove;
    private int selected = -1;
    private List<Chess.Move> selectedMoves = Collections.emptyList();
    private boolean humanWhite = true;
    private OnSquareTapListener tapListener;

    private final Paint squarePaint = new Paint();
    private final Paint piecePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint hintPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint ringPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

    private static final int COL_DARK = 0xFF769656;
    private static final int COL_LIGHT = 0xFFEEEED2;

    public BoardView(Context ctx) {
        super(ctx);
        setLayerType(View.LAYER_TYPE_SOFTWARE, null);
        piecePaint.setTypeface(Typeface.DEFAULT);
        piecePaint.setTextAlign(Paint.Align.CENTER);
        squarePaint.setStyle(Paint.Style.FILL);
        hintPaint.setStyle(Paint.Style.FILL);
        hintPaint.setColor(0x88143C14);
        ringPaint.setStyle(Paint.Style.STROKE);
        ringPaint.setColor(0xCCFF2828);
        setClickable(true);
    }

    public void setTapListener(OnSquareTapListener l) { this.tapListener = l; }

    public void setPosition(Chess state, Chess.Move lastMove, int selected,
                            List<Chess.Move> selectedMoves, boolean humanWhite) {
        this.state = state;
        this.lastMove = lastMove;
        this.selected = selected;
        this.selectedMoves = selectedMoves == null ? Collections.<Chess.Move>emptyList() : selectedMoves;
        this.humanWhite = humanWhite;
        invalidate();
    }

    @Override protected void onMeasure(int widthSpec, int heightSpec) {
        int w = MeasureSpec.getSize(widthSpec);
        if (MeasureSpec.getMode(widthSpec) == MeasureSpec.UNSPECIFIED) {
            w = (int) (320 * getResources().getDisplayMetrics().density);
        }
        setMeasuredDimension(w, w);
    }

    private static String glyph(char p) {
        switch (Character.toLowerCase(p)) {
            case 'k': return "\u265A";
            case 'q': return "\u265B";
            case 'r': return "\u265C";
            case 'b': return "\u265D";
            case 'n': return "\u265E";
            case 'p': return "\u265F";
            default: return "";
        }
    }

    @Override protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        if (state == null) return;
        float size = Math.min(getWidth(), getHeight());
        float cell = size / 8f;
        float ox = (getWidth() - size) / 2f;
        float oy = (getHeight() - size) / 2f;

        boolean check = state.inCheck();
        int ksq = check ? Chess.findKing(state.b, state.white) : -1;

        for (int row = 0; row < 8; row++) {
            for (int col = 0; col < 8; col++) {
                int rank = humanWhite ? 7 - row : row;
                int file = humanWhite ? col : 7 - col;
                int sq = rank * 8 + file;
                float x = ox + col * cell;
                float y = oy + row * cell;

                squarePaint.setColor(((rank + file) % 2 == 0) ? COL_DARK : COL_LIGHT);
                canvas.drawRect(x, y, x + cell, y + cell, squarePaint);

                if (lastMove != null && (sq == lastMove.from || sq == lastMove.to)) {
                    squarePaint.setColor(0x66FFD700);
                    canvas.drawRect(x, y, x + cell, y + cell, squarePaint);
                }
                if (sq == selected) {
                    squarePaint.setColor(0x661E8CFF);
                    canvas.drawRect(x, y, x + cell, y + cell, squarePaint);
                }
                if (check && sq == ksq) {
                    ringPaint.setStrokeWidth(Math.max(2f, cell * 0.08f));
                    float inset = cell * 0.07f;
                    canvas.drawRect(x + inset, y + inset, x + cell - inset, y + cell - inset, ringPaint);
                }
                for (Chess.Move m : selectedMoves) {
                    if (m.to == sq) {
                        canvas.drawCircle(x + cell / 2f, y + cell / 2f, cell * 0.14f, hintPaint);
                        break;
                    }
                }

                char p = state.b[sq];
                if (p != '.') {
                    float cx = x + cell / 2f;
                    float cy = y + cell / 2f;
                    piecePaint.setTextSize(cell * 0.78f);
                    Paint.FontMetrics fm = piecePaint.getFontMetrics();
                    float baseline = cy - (fm.ascent + fm.descent) / 2f;
                    boolean whitePiece = Chess.isWhitePiece(p);
                    if (whitePiece) {
                        piecePaint.setColor(Color.WHITE);
                        piecePaint.setShadowLayer(cell * 0.05f, 0, cell * 0.015f, 0xCC000000);
                    } else {
                        piecePaint.setColor(0xFF141414);
                        piecePaint.setShadowLayer(cell * 0.045f, 0, cell * 0.012f, 0x99FFFFFF);
                    }
                    canvas.drawText(glyph(p), cx, baseline, piecePaint);
                }
            }
        }
    }

    @Override public boolean onTouchEvent(MotionEvent ev) {
        if (ev.getAction() == MotionEvent.ACTION_UP && tapListener != null && state != null) {
            float size = Math.min(getWidth(), getHeight());
            float cell = size / 8f;
            float ox = (getWidth() - size) / 2f;
            float oy = (getHeight() - size) / 2f;
            int col = (int) ((ev.getX() - ox) / cell);
            int row = (int) ((ev.getY() - oy) / cell);
            if (col >= 0 && col < 8 && row >= 0 && row < 8) {
                int rank = humanWhite ? 7 - row : row;
                int file = humanWhite ? col : 7 - col;
                tapListener.onSquareTap(rank * 8 + file);
            }
            return true;
        }
        return true;
    }
}
