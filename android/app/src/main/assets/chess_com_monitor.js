(function () {
  if (window.__chessBrainMonitorInstalled) return;
  window.__chessBrainMonitorInstalled = true;

  const TOKEN = "__CB_TOKEN__";
  const SVG_NS = "http://www.w3.org/2000/svg";
  const ARROW_COLORS = ["#27d17c", "#49a8ff", "#ffb02e"];

  const bridge = window.ChessBrainNative;
  let lastNotice = "";
  let lastNoticeAt = 0;
  function notify(message) {
    const msg = String(message || "");
    const now = Date.now();
    if (msg === lastNotice && now - lastNoticeAt < 4000) return;
    lastNotice = msg;
    lastNoticeAt = now;
    try {
      if (bridge) bridge.onMonitorStatus(msg, TOKEN);
    } catch (_) {}
  }
  function sendState(fen, complete) {
    try {
      if (!bridge) return false;
      bridge.onBoardState(String(fen), !!complete, TOKEN);
      return true;
    } catch (_) {
      return false;
    }
  }

  let enabled = true;
  let cachedBoard = null;

  function rectOk(r) {
    return !!r && r.width > 100 && r.height > 100 && Math.abs(r.width - r.height) < 40;
  }

  function boardElement() {
    if (cachedBoard && cachedBoard.isConnected) {
      const r = cachedBoard.getBoundingClientRect();
      if (!rectOk(r)) cachedBoard = null;
    }
    if (cachedBoard) return cachedBoard;

    const selectors = ["wc-chess-board", "chess-board", "#board", ".board"];
    for (const selector of selectors) {
      let list;
      try { list = document.querySelectorAll(selector); } catch (_) { continue; }
      for (const candidate of list) {
        if (!rectOk(candidate.getBoundingClientRect())) continue;
        if (selector === "#board" || selector === ".board") {
          const hasPieces = !!candidate.querySelector(".piece");
          if (!hasPieces && !candidate.shadowRoot && !candidate.game) continue;
        }
        cachedBoard = candidate;
        return candidate;
      }
    }
    return null;
  }

  function normalizeFullFen(value) {
    if (typeof value !== "string") return null;
    const fields = value.trim().split(/\s+/);
    if (fields.length !== 6) return null;
    if (fields[0].split("/").length !== 8) return null;
    if (!/^[rnbqkpRNBQKP1-8\/]+$/.test(fields[0])) return null;
    if (fields[1] !== "w" && fields[1] !== "b") return null;
    return fields.join(" ");
  }

  function getFullFen(board) {
    const candidates = [];
    try {
      const game = board.game;
      if (game) {
        const names = ["getFEN", "getFen", "getFenString", "fen", "FEN"];
        for (const name of names) {
          try {
            const value = typeof game[name] === "function" ? game[name]() : game[name];
            if (value != null) candidates.push(value);
          } catch (_) {}
        }
      }
    } catch (_) {}
    try {
      const attrs = ["game-fen", "fen", "data-fen", "data-game-fen"];
      for (const attr of attrs) {
        const value = board.getAttribute(attr);
        if (value) candidates.push(value);
      }
    } catch (_) {}
    for (const candidate of candidates) {
      const fen = normalizeFullFen(candidate);
      if (fen) return fen;
    }
    return null;
  }

  function parseSquare(node) {
    if (!node) return null;
    let raw = "";
    try { raw = String(node.className && node.className.baseVal != null ? node.className.baseVal : node.className || ""); } catch (_) {}
    let m = raw.match(/\bsquare-([a-h])([1-8])\b/i);
    if (m) return { file: m[1].toLowerCase(), rank: m[2] };
    m = raw.match(/\bsquare-([1-8])([1-8])\b/);
    if (m) return { file: String.fromCharCode(97 + (parseInt(m[1], 10) - 1)), rank: m[2] };
    m = raw.match(/\b(?:square|sq)-([a-h][1-8])\b/i);
    if (m) return { file: m[1][0].toLowerCase(), rank: m[1][1] };
    try {
      const ds = node.getAttribute("data-square") || node.getAttribute("data-sq") || "";
      m = String(ds).match(/^([a-h])([1-8])$/i);
      if (m) return { file: m[1].toLowerCase(), rank: m[2] };
    } catch (_) {}
    return null;
  }

  function parsePiece(node) {
    if (!node) return null;
    let raw = "";
    try { raw = String(node.className && node.className.baseVal != null ? node.className.baseVal : node.className || ""); } catch (_) {}
    const m = raw.match(/(?:^|\s)([wb])([pnbrqk])(?:\s|$)/i);
    if (!m) return null;
    return m[1].toLowerCase() === "w" ? m[2].toUpperCase() : m[2].toLowerCase();
  }

  function detectTurn(board) {
    const candidates = [];
    try {
      candidates.push(board.getAttribute("data-turn"));
      candidates.push(board.getAttribute("turn"));
    } catch (_) {}
    try {
      const game = board.game;
      if (game) {
        const names = ["getTurn", "turn", "getActiveColor", "activeColor"];
        for (const name of names) {
          try {
            const value = typeof game[name] === "function" ? game[name]() : game[name];
            if (value != null) candidates.push(value);
          } catch (_) {}
        }
      }
    } catch (_) {}
    for (const value of candidates) {
      if (value === "white" || value === "w" || value === true) return "w";
      if (value === "black" || value === "b") return "b";
    }
    try {
      const clocks = document.querySelectorAll(".clock-player-turn, [class*='clock'][class*='turn']");
      for (const node of clocks) {
        const cls = " " + String(node.className || "") + " ";
        if (/\bclock-white\b|\bwhite\b/.test(cls)) return "w";
        if (/\bclock-black\b|\bblack\b/.test(cls)) return "b";
      }
    } catch (_) {}
    return null;
  }

  function getDomFen(board) {
    const scope = board.shadowRoot || board;
    if (!scope || !scope.querySelectorAll) return null;
    const pieces = Array.from(scope.querySelectorAll(".piece"));
    if (!pieces.length) return null;
    const squares = new Map();
    for (const node of pieces) {
      const piece = parsePiece(node);
      const square = parseSquare(node);
      if (!piece || !square) continue;
      const key = square.file + square.rank;
      if (squares.has(key)) return null;
      squares.set(key, piece);
    }
    if (squares.size < 2 || squares.size > 32) return null;
    let whiteKings = 0, blackKings = 0;
    for (const p of squares.values()) {
      if (p === "K") whiteKings++;
      if (p === "k") blackKings++;
    }
    if (whiteKings !== 1 || blackKings !== 1) return null;

    let placement = "";
    for (let rank = 8; rank >= 1; rank--) {
      let empty = 0;
      for (let file = 1; file <= 8; file++) {
        const fileChar = String.fromCharCode(96 + file);
        const piece = squares.get(fileChar + rank);
        if (!piece) {
          empty++;
        } else {
          if (empty) { placement += empty; empty = 0; }
          placement += piece;
        }
      }
      if (empty) placement += empty;
      if (rank > 1) placement += "/";
    }
    const turn = detectTurn(board);
    if (turn !== "w" && turn !== "b") return null;
    return placement + " " + turn + " - - 0 1";
  }

  function stateFor(board) {
    const full = getFullFen(board);
    if (full) return { fen: full, complete: true, source: "game" };
    const dom = getDomFen(board);
    if (dom) return { fen: dom, complete: false, source: "dom" };
    return null;
  }

  // ---------- Overlay ----------
  function makeSvg(tag, attrs) {
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const key in attrs) {
        if (Object.prototype.hasOwnProperty.call(attrs, key)) el.setAttribute(key, attrs[key]);
      }
    }
    return el;
  }

  function ensureOverlay() {
    let svg = document.getElementById("chessbrain-overlay-svg");
    if (!svg || !svg.isConnected) {
      svg = makeSvg("svg", {
        id: "chessbrain-overlay-svg",
        style: "position:fixed;inset:0;width:100vw;height:100vh;pointer-events:none;z-index:2147483646;overflow:visible"
      });
      const defs = makeSvg("defs");
      for (let i = 0; i < ARROW_COLORS.length; i++) {
        const marker = makeSvg("marker", {
          id: "cb-arrow-head-" + i,
          markerWidth: "8", markerHeight: "8", refX: "6", refY: "4", orient: "auto",
          markerUnits: "strokeWidth"
        });
        marker.appendChild(makeSvg("path", { d: "M0,0 L8,4 L0,8 Z", fill: ARROW_COLORS[i] }));
        defs.appendChild(marker);
      }
      svg.appendChild(defs);
      for (let i = 0; i < ARROW_COLORS.length; i++) {
        svg.appendChild(makeSvg("path", {
          id: "cb-arrow-" + i,
          d: "",
          fill: "none",
          stroke: ARROW_COLORS[i],
          "stroke-width": i === 0 ? "8" : "5",
          "stroke-linecap": "round",
          "stroke-linejoin": "round",
          "marker-end": "url(#cb-arrow-head-" + i + ")",
          opacity: i === 0 ? "0.94" : "0.72",
          style: "display:none"
        }));
      }
      document.documentElement.appendChild(svg);
    }

    let badge = document.getElementById("chessbrain-overlay-badge");
    if (!badge || !badge.isConnected) {
      badge = document.createElement("div");
      badge.id = "chessbrain-overlay-badge";
      badge.style.cssText = [
        "position:fixed",
        "z-index:2147483647",
        "pointer-events:none",
        "display:none",
        "max-width:min(360px,calc(100vw - 8px))",
        "padding:7px 9px",
        "border-radius:9px",
        "background:rgba(14,19,27,0.90)",
        "color:#f3f6fb",
        "border:1px solid rgba(255,255,255,0.22)",
        "box-shadow:0 4px 18px rgba(0,0,0,0.45)",
        "font:600 12px/1.38 system-ui,-apple-system,Segoe UI,Roboto,sans-serif",
        "white-space:pre-line",
        "box-sizing:border-box"
      ].join(";");
      document.documentElement.appendChild(badge);
    }
    return svg;
  }

  function squareCenter(board, square) {
    const r = board.getBoundingClientRect();
    const flipped = board.classList ? board.classList.contains("flipped") : false;
    let file = square.charCodeAt(0) - 97;
    let rank = Number(square[1]) - 1;
    if (flipped) {
      file = 7 - file;
      rank = 7 - rank;
    }
    const cell = r.width / 8;
    return {
      x: r.left + (file + 0.5) * cell,
      y: r.top + (7 - rank + 0.5) * cell
    };
  }

  function validMove(move) {
    return typeof move === "string" && /^[a-h][1-8][a-h][1-8][qrbn]?$/.test(move);
  }

  let lastData = null;
  let redrawScheduled = false;

  function clearOverlay() {
    const svg = document.getElementById("chessbrain-overlay-svg");
    if (svg) {
      for (let i = 0; i < ARROW_COLORS.length; i++) {
        const path = svg.querySelector("#cb-arrow-" + i);
        if (path) { path.setAttribute("d", ""); path.style.display = "none"; }
      }
    }
    const badge = document.getElementById("chessbrain-overlay-badge");
    if (badge) badge.style.display = "none";
  }

  function redraw() {
    redrawScheduled = false;
    const svg = ensureOverlay();
    const badge = document.getElementById("chessbrain-overlay-badge");
    const data = lastData;
    const board = boardElement();

    if (!data || !board) {
      clearOverlay();
      return;
    }

    const lines = [];
    if (data.message) {
      lines.push(String(data.message));
    } else if (data.thinking) {
      lines.push("⏳ Đang phân tích…");
    } else {
      let first = data.best ? ("Nước tốt nhất: " + data.best) : "Không có gợi ý";
      if (data.eval) first += "   |   Eval (Trắng): " + data.eval;
      lines.push(first);
      if (data.top && data.top.length) {
        const parts = [];
        for (let i = 0; i < data.top.length && i < 3; i++) {
          const item = data.top[i];
          if (!item || !item.m) continue;
          parts.push((i + 1) + ". " + item.m + (item.s ? " (" + item.s + ")" : ""));
        }
        if (parts.length) lines.push(parts.join("   "));
      }
    }
    if (data.pv) lines.push("PV: " + String(data.pv));
    if (data.info) lines.push(String(data.info));
    if (data.note) lines.push("⚠ " + String(data.note));

    badge.textContent = lines.join("\n");
    badge.style.display = "block";

    const moves = [];
    if (!data.thinking && !data.message) {
      if (data.best && validMove(data.best)) moves.push(data.best);
      if (data.top) {
        for (const item of data.top) {
          if (item && item.m && validMove(item.m) && moves.indexOf(item.m) < 0) moves.push(item.m);
        }
      }
    }
    for (let i = 0; i < ARROW_COLORS.length; i++) {
      const path = svg.querySelector("#cb-arrow-" + i);
      if (!path) continue;
      const move = moves[i];
      if (!move) {
        path.setAttribute("d", "");
        path.style.display = "none";
        continue;
      }
      const from = move.slice(0, 2);
      const to = move.slice(2, 4);
      const a = squareCenter(board, from);
      const z = squareCenter(board, to);
      path.setAttribute("d", "M" + a.x + " " + a.y + " L" + z.x + " " + z.y);
      path.style.display = "";
    }

    const r = board.getBoundingClientRect();
    const vw = window.innerWidth || document.documentElement.clientWidth || 0;
    const vh = window.innerHeight || document.documentElement.clientHeight || 0;
    const h = badge.offsetHeight;
    const above = r.top - h - 6;
    const below = r.bottom + 6;
    let top;
    if (above >= 4) top = above;
    else if (below + h <= vh - 4) top = below;
    else top = Math.max(4, Math.min(r.bottom - h - 4, vh - h - 4));
    const left = Math.max(4, Math.min(r.left, Math.max(4, vw - badge.offsetWidth - 4)));
    badge.style.left = left + "px";
    badge.style.top = top + "px";
  }

  function requestRedraw() {
    if (redrawScheduled) return;
    redrawScheduled = true;
    requestAnimationFrame(redraw);
  }

  function parseData(arg) {
    try {
      if (typeof arg === "string") return JSON.parse(arg);
      return arg || null;
    } catch (_) {
      return null;
    }
  }

  window.ChessBrainOverlay = {
    draw(arg) {
      const data = parseData(arg);
      if (!data) return;
      lastData = data;
      requestRedraw();
    },
    clear() {
      lastData = null;
      clearOverlay();
    }
  };

  // ---------- Monitor ----------
  let previousKey = "";
  let stable = 0;
  let sentKey = "";

  function scan(boardHint) {
    const board = boardHint || boardElement();
    if (!board) {
      if (enabled) notify("Chưa thấy bàn cờ chess.com");
      return;
    }
    const state = stateFor(board);
    if (!state) {
      stable = 0;
      if (enabled) notify("Đã thấy bàn cờ • chưa đọc được thế cờ");
      return;
    }
    const key = state.fen + (state.complete ? "|c" : "|d");
    if (key === previousKey) stable++;
    else { previousKey = key; stable = 1; }

    if (!enabled) return;
    const need = state.complete ? 2 : 3;
    if (stable < need) return;
    if (key === sentKey) return;

    sentKey = key;
    if (!sendState(state.fen, state.complete)) {
      sentKey = "";
    } else {
      notify(state.complete ? "Đã đọc thế cờ • đang phân tích" : "Đã đọc thế cờ (ước lượng)");
    }
  }

  window.ChessBrainMonitor = {
    setEnabled(value) {
      enabled = !!value;
      sentKey = "";
      previousKey = "";
      stable = 0;
      if (!enabled) {
        lastData = null;
        clearOverlay();
      } else {
        setTimeout(function () {
          const board = boardElement();
          bindBoard(board);
          scan(board);
        }, 40);
      }
    }
  };

  let scanScheduled = false;
  let observedBoard = null;
  const boardObserver = new MutationObserver(function (records) {
    if (records.some(function (record) {
      return record.type === "attributes" && record.target === observedBoard && record.attributeName === "class";
    })) {
      requestRedraw();
    }
    if (scanScheduled) return;
    scanScheduled = true;
    requestAnimationFrame(function () {
      scanScheduled = false;
      scan(observedBoard || boardElement());
    });
  });

  function bindBoard(board) {
    if (board === observedBoard) return false;
    boardObserver.disconnect();
    observedBoard = board;
    if (!board) return true;
    const options = {
      subtree: true,
      childList: true,
      attributes: true,
      attributeFilter: ["class", "data-turn", "game-fen", "fen", "data-fen"]
    };
    try { boardObserver.observe(board, options); } catch (_) {}
    try { if (board.shadowRoot) boardObserver.observe(board.shadowRoot, options); } catch (_) {}
    return true;
  }

  const initialBoard = boardElement();
  bindBoard(initialBoard);
  scan(initialBoard);

  setInterval(function () {
    const board = boardElement();
    const changed = bindBoard(board);
    scan(board);
    if (changed) requestRedraw();
  }, 800);

  window.addEventListener("resize", requestRedraw, { passive: true });
  window.addEventListener("scroll", requestRedraw, { passive: true, capture: true });
  try {
    if (window.visualViewport) window.visualViewport.addEventListener("resize", requestRedraw, { passive: true });
  } catch (_) {}

  notify("Bộ đọc bàn cờ Chess Brain đã sẵn sàng");
})();
