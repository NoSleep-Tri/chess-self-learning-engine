"""Xem trực quan AI tự chơi: chạy 1 ván và xuất file HTML có bàn cờ động.

Ví dụ:
    python watch.py --simulations 20 --max-plies 100
    python watch.py --human white          # bạn đấu, AI đáp trả
    Mở game.html trong browser để xem phát lại từng nước.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import replace

import chess
import torch

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace",
                           line_buffering=True)
except Exception:
    pass

from chess_game import cheap_terminal_value
from config import Config
from mcts import run_mcts
from network import ChessNet
from self_play import _choose_move
from trainer import load_checkpoint


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8">
<title>AI self-play - xem lại ván cờ</title>
<style>
 body { background:#1e1e24; color:#eee; font-family:system-ui,Segoe UI,sans-serif; margin:24px; }
 h1 { font-size:20px; margin:0 0 12px; }
 .wrap { display:flex; gap:28px; align-items:flex-start; flex-wrap:wrap; }
 .board { width:480px; height:480px; display:grid;
          grid-template-columns:repeat(8,1fr); border:4px solid #555; }
 .sq { display:flex; align-items:center; justify-content:center;
       font-size:44px; line-height:1; user-select:none; }
 .dark { background:#769656; } .light { background:#eeeed2; }
 .last { box-shadow:inset 0 0 0 6px rgba(255,215,0,.75); }
 .piece-w { color:#fff; text-shadow:0 1px 2px #000,0 0 3px #000; }
 .piece-b { color:#141414; text-shadow:0 1px 1px #fff,0 0 2px #fff; }
 .panel { max-width:420px; }
 .controls button { font-size:16px; padding:6px 12px; margin:0 4px 8px 0; cursor:pointer; }
 .info { margin:10px 0; font-size:15px; }
 .info b { color:#7ee787; }
 .moves { height:430px; overflow:auto; background:#26262c; border:1px solid #444;
          padding:8px; border-radius:6px; }
 .moves button { display:inline-block; margin:2px 3px; padding:3px 7px; font-size:13px;
                 background:#333; color:#ddd; border:1px solid #555; border-radius:4px; cursor:pointer; }
 .moves button.cur { background:#7ee787; color:#111; font-weight:bold; }
 .small { color:#999; font-size:13px; }
 input[type=range] { width:160px; }
</style></head><body>
<h1>Engine tự chơi — phát lại ván cờ</h1>
<div class="wrap">
  <div class="board" id="board"></div>
  <div class="panel">
    <div class="controls">
      <button id="first">⏮</button><button id="prev">◀</button>
      <button id="play">▶ Phát</button><button id="next">▶</button>
      <button id="last">⏭</button>
    </div>
    <div class="info" id="info"></div>
    <div class="small">Tốc độ <input type="range" id="speed" min="100" max="1500" value="500"></div>
    <div class="moves" id="moves"></div>
    <div class="small">Checkpoint: __CKPT__ | simulations: __SIMS__ | kết quả: __RESULT__</div>
  </div>
</div>
<script>
const FENS = __FENS__;
const MOVES = __MOVES__;
const INIT = "__INIT__";
const GLYPH = {K:'♔',Q:'♕',R:'♖',B:'♗',N:'♘',P:'♙',
               k:'♚',q:'♛',r:'♜',b:'♝',n:'♞',p:'♟'};
let idx = 0, timer = null;

function boardFromFen(fen) {
  const rows = fen.split(' ')[0].split('/');
  const cells = [];
  rows.forEach(row => {
    let file = 0;
    for (const ch of row) {
      if (/[1-8]/.test(ch)) { for (let i=0;i<+ch;i++) cells.push(null), file++; }
      else { cells.push(ch); file++; }
    }
  });
  return cells; // index = rank*8 + file, rank 0 = hàng 1
}
function render(pos) {
  const b = document.getElementById('board'); b.innerHTML='';
  const cells = boardFromFen(pos===0 ? INIT : FENS[pos-1]);
  const last = pos>0 ? MOVES[pos-1].sq : null;
  for (let rank=7; rank>=0; rank--) for (let file=0; file<8; file++) {
    const i = rank*8+file;
    const d = document.createElement('div');
    d.className = 'sq ' + ((rank+file)%2===0 ? 'dark' : 'light');
    if (last && (i===last.from || i===last.to)) d.className += ' last';
    const p = cells[i];
    if (p) {
      const s = document.createElement('span');
      s.textContent = GLYPH[p];
      s.className = p===p.toUpperCase() ? 'piece-w' : 'piece-b';
      d.appendChild(s);
    }
    b.appendChild(d);
  }
  const info = document.getElementById('info');
  if (pos===0) info.innerHTML = '<b>Vị trí ban đầu</b> — nhấn ▶ để xem AI đi';
  else {
    const m = MOVES[pos-1];
    info.innerHTML = 'Nước <b>'+pos+'</b>: '+m.san+' ('+m.uci+')'+
      ' | bên đi: <b>'+(pos%2===0?'trắng':'đen')+'</b>'+
      ' | value: <b>'+m.value.toFixed(3)+'</b>'+
      ' | thăm: <b>'+m.n+'</b>';
  }
  document.querySelectorAll('#moves button').forEach((el,j)=>
    el.className = (j===pos-1?'cur':''));
}
function buildMoves() {
  const box = document.getElementById('moves'); box.innerHTML='';
  MOVES.forEach((m,j)=>{
    const b=document.createElement('button'); b.textContent=(j+1)+'. '+m.san;
    b.onclick=()=>{stop(); idx=j+1; render(idx);}; box.appendChild(b);
  });
}
function stop(){ if(timer){clearInterval(timer);timer=null;} document.getElementById('play').textContent='▶ Phát'; }
function play(){
  if(timer){stop();return;}
  document.getElementById('play').textContent='❚❚ Tạm dừng';
  timer=setInterval(()=>{ if(idx>=MOVES.length){stop();return;} idx++; render(idx); },
                    +document.getElementById('speed').value);
}
document.getElementById('first').onclick=()=>{stop();idx=0;render(idx);};
document.getElementById('prev').onclick=()=>{stop();idx=Math.max(0,idx-1);render(idx);};
document.getElementById('next').onclick=()=>{stop();idx=Math.min(MOVES.length,idx+1);render(idx);};
document.getElementById('last').onclick=()=>{stop();idx=MOVES.length;render(idx);};
document.getElementById('play').onclick=play;
buildMoves(); render(0);
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Xem trực quan AI tự chơi")
    ap.add_argument("--checkpoint", default="checkpoints/best.pt")
    ap.add_argument("--simulations", type=int, default=20)
    ap.add_argument("--human", choices=["white", "black"], default=None)
    ap.add_argument("--max-plies", type=int, default=100)
    ap.add_argument("--output", default="game.html")
    args = ap.parse_args()

    ckpt = load_checkpoint(args.checkpoint, "cpu")
    config = Config(**ckpt["config"])
    config = replace(config, num_simulations=args.simulations,
                     max_plies=args.max_plies)
    model = ChessNet(config)
    model.load_state_dict(ckpt["model"])
    model.eval()

    board = chess.Board()
    initial_fen = board.fen()
    records = []
    ended_rep = False
    seen = defaultdict(int)
    seen[board._transposition_key()] += 1
    seen_placement = defaultdict(int)
    seen_placement[board.board_fen()] += 1
    last_by_color = {chess.WHITE: None, chess.BLACK: None}
    seen_moves = defaultdict(int)
    human_white = args.human == "white"
    human_black = args.human == "black"

    print("Đang chạy một ván để xem... (Ctrl+C nếu muốn dừng)")
    while len(records) < args.max_plies:
        if cheap_terminal_value(board, config.no_progress_plies) is not None:
            break
        if (getattr(config, "detect_repetition", True)
                and board.is_repetition(getattr(config, "repetition_count", 3))):
            ended_rep = True
            break
        is_human_turn = ((board.turn == chess.WHITE and human_white) or
                         (board.turn == chess.BLACK and human_black))
        if is_human_turn:
            print(board)
            text = input("Bạn đi (UCI): ").strip()
            try:
                move = chess.Move.from_uci(text)
            except ValueError:
                print("UCI sai"); continue
            if move not in board.legal_moves:
                print("Nước không hợp lệ"); continue
            value, visits = 0.0, 0
        else:
            result = run_mcts(board, [], model, config,
                              temperature=config.temp_final, add_noise=True)
            if not result.moves:
                break
            # Giống hệt self_play: lọc nước dẫn tới vị trí đã thấy
            move = _choose_move(board, result.moves, result.move_probs, seen, config,
                                last_by_color, seen_placement, seen_moves)
            value = float(result.root_value)
            visits = int(sum(result.policy_target > 0) * config.num_simulations)
        san = board.san(move)
        from_sq, to_sq = move.from_square, move.to_square
        mover = board.turn
        board.push(move)
        seen[board._transposition_key()] += 1
        seen_placement[board.board_fen()] += 1
        last_by_color[mover] = move
        seen_moves[(mover, move.from_square, move.to_square)] += 1
        records.append({
            "uci": move.uci(), "san": san, "fen": board.fen(),
            "value": round(value, 4), "n": visits,
            "sq": {"from": from_sq, "to": to_sq},
        })

    value = cheap_terminal_value(board, config.no_progress_plies)
    if value == -1.0:
        result_text = "Thắng: " + ("đen" if board.turn == chess.WHITE else "trắng")
    elif ended_rep:
        result_text = "Hoà do lặp 3 lần"
    else:
        result_text = "Hoà"

    fens = [r["fen"] for r in records]
    html = (HTML_TEMPLATE
            .replace("__FENS__", json.dumps(fens, ensure_ascii=False).replace("</", "<\\/"))
            .replace("__MOVES__", json.dumps(records, ensure_ascii=False).replace("</", "<\\/"))
            .replace("__INIT__", initial_fen)
            .replace("__CKPT__", args.checkpoint)
            .replace("__SIMS__", str(args.simulations))
            .replace("__RESULT__", result_text))
    with open(args.output, "w", encoding="utf-8") as fh:
        fh.write(html)

    print(f"Xong: {len(records)} nước, {result_text}. Mở {args.output} trong browser.")


if __name__ == "__main__":
    main()
