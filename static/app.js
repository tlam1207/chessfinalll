const FILES = ["a", "b", "c", "d", "e", "f", "g", "h"];
const RANKS = ["8", "7", "6", "5", "4", "3", "2", "1"];

const UNICODE_PIECES = {
  P: "♙", R: "♖", N: "♘", B: "♗", Q: "♕", K: "♔",
  p: "♟", r: "♜", n: "♞", b: "♝", q: "♛", k: "♚",
};

const PIECE_VI = {
  P: "Tốt trắng", R: "Xe trắng", N: "Mã trắng", B: "Tượng trắng", Q: "Hậu trắng", K: "Vua trắng",
  p: "Tốt đen", r: "Xe đen", n: "Mã đen", b: "Tượng đen", q: "Hậu đen", k: "Vua đen",
};

const ORIENT_VI = {
  white_bottom: "Trắng ở DƯỚI",
  white_top: "Trắng ở TRÊN",
  white_left: "Trắng ở TRÁI",
  white_right: "Trắng ở PHẢI",
};

// Tab 1 state
let singleFile = null;
let singleLastData = null;
let singlePieceMap = {};
let singleSelectedSquare = null;
let singleManualCorners = null;
let singleSyncOrientation = true;

// 4-Corner Editor state
const CORNER_LABELS = ["TL", "TR", "BR", "BL"];
const CORNER_COLORS = ["#f97316", "#38bdf8", "#e879f9", "#facc15"];
let cornerImg = null;
let cornerPts = [];
let cornerScale = 1.0;
let draggingCornerIdx = -1;

// Tab 2 state
let cmpBeforeFile = null;
let cmpAfterFile = null;
let cmpLastData = null;
let cmpBeforeMap = {};
let cmpAfterMap = {};
let cmpBeforeSelectedSq = null;
let cmpAfterSelectedSq = null;
let cmpLastMoveAnalysis = null;
let cmpManualCornersBefore = null;
let cmpManualCornersAfter = null;
let cmpEditingSide = null; // "before" | "after"
let cmpCornerImg = null;
let cmpCornerPts = [];
let cmpCornerScale = 1.0;
let cmpDraggingIdx = -1;
let cmpStepIndex = 1; // Bước 1: Ảnh 1 -> Ảnh 2; Bước 2: Ảnh 2 -> Ảnh 3...
let cmpLockedBeforeMap = null; // Giữ nguyên bàn 2D đã sửa tay khi cập nhật Ảnh 2 -> Ảnh 1
let cmpMoveHistory = [];

// ==================== TABS ====================
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.onclick = () => {
    stopAllWebcams();
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  };
});

// ==================== SLIDERS ====================
const bindSlider = (id, labelId) => {
  const el = document.getElementById(id);
  const lbl = document.getElementById(labelId);
  el.oninput = () => { lbl.textContent = el.value; };
};
bindSlider("bConf", "bConfVal");
bindSlider("pConf", "pConfVal");
bindSlider("cmpBConf", "cmpBConfVal");
bindSlider("cmpPConf", "cmpPConfVal");

const BOARD_METHOD_VI = {
  hybrid: "Kết hợp AI + XLA",
  hybrid_xla_fallback: "Kết hợp (XLA dự phòng)",
  model_only: "Chỉ Model AI",
  xla_only: "Chỉ Xử lý ảnh (XLA)",
  manual: "Chỉnh tay 4 góc",
};

// ==================== UPLOAD & DRAG-DROP ====================
function showPreviewThumb(file, previewId, iconId) {
  const img = document.getElementById(previewId);
  const icon = iconId ? document.getElementById(iconId) : null;
  if (!img) return;
  if (!file) {
    img.style.display = "none";
    img.src = "";
    if (icon) icon.style.display = "block";
    return;
  }
  img.src = URL.createObjectURL(file);
  img.style.display = "block";
  if (icon) icon.style.display = "none";
}

function bindDropzone(dropId, inputId, onFile) {
  const drop = document.getElementById(dropId);
  const inp = document.getElementById(inputId);

  inp.onchange = () => {
    if (inp.files.length > 0) onFile(inp.files[0]);
  };
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("dragover"); };
  drop.ondragleave = () => drop.classList.remove("dragover");
  drop.ondrop = (e) => {
    e.preventDefault();
    drop.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) onFile(e.dataTransfer.files[0]);
  };
}

bindDropzone("singleDrop", "singleFile", (f) => {
  singleFile = f;
  singleManualCorners = null;
  closeCornerEditor();
  document.getElementById("singleDropText").textContent = "✅ " + f.name;
  runSingleAnalyze();
});

bindDropzone("cmpBeforeDrop", "cmpBeforeFile", (f) => {
  cmpBeforeFile = f;
  cmpManualCornersBefore = null;
  cmpLockedBeforeMap = null;
  closeCmpCornerEditor();
  document.getElementById("cmpBeforeText").textContent = "✅ " + f.name;
  showPreviewThumb(f, "cmpBeforePreview", "cmpBeforeIcon");
});

bindDropzone("cmpAfterDrop", "cmpAfterFile", (f) => {
  cmpAfterFile = f;
  cmpManualCornersAfter = null;
  closeCmpCornerEditor();
  document.getElementById("cmpAfterText").textContent = "✅ " + f.name;
  showPreviewThumb(f, "cmpAfterPreview", "cmpAfterIcon");
  syncCompareStepUI();
});

// ==================== ORIENTATION & BOARD RENDERER ====================
function gridToChessRC(rawR, rawC, orientation) {
  if (orientation === "white_top") return [7 - rawR, 7 - rawC];
  if (orientation === "white_left") return [7 - rawC, rawR];
  if (orientation === "white_right") return [rawC, 7 - rawR];
  return [rawR, rawC];
}

function chessRCToGrid(cr, cc, orientation) {
  if (orientation === "white_top") return [7 - cr, 7 - cc];
  if (orientation === "white_left") return [cc, 7 - cr];
  if (orientation === "white_right") return [7 - cc, cr];
  return [cr, cc];
}

function pieceMapToFen(pm) {
  const rows = [];
  for (let r = 0; r < 8; r++) {
    let empty = 0;
    let s = "";
    for (let c = 0; c < 8; c++) {
      const ch = pm[FILES[c] + RANKS[r]];
      if (!ch) empty++;
      else { if (empty) { s += empty; empty = 0; } s += ch; }
    }
    if (empty) s += empty;
    rows.push(s);
  }
  return rows.join("/");
}

function getSingleFullFen() {
  return pieceMapToFen(singlePieceMap);
}

async function copyTextToClipboard(text, btnEl) {
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    if (btnEl) {
      const old = btnEl.textContent;
      btnEl.textContent = "✅ Đã Copy";
      setTimeout(() => { btnEl.textContent = old; }, 1200);
    }
  } catch {
    prompt("Copy chuỗi FEN:", text);
  }
}

function renderMoveArrowSvg(svgId, arrow, orientation = "white_bottom") {
  const svg = document.getElementById(svgId);
  if (!svg) return;
  svg.innerHTML = "";
  if (!arrow || !arrow.from || !arrow.to || arrow.from === arrow.to) return;

  const sqToCenter = (sq) => {
    const cc = FILES.indexOf(sq[0]);
    const cr = RANKS.indexOf(sq[1]);
    if (cc < 0 || cr < 0) return null;
    const [rawR, rawC] = chessRCToGrid(cr, cc, orientation);
    return [rawC * 100 + 50, rawR * 100 + 50];
  };

  const p1 = sqToCenter(arrow.from);
  const p2 = sqToCenter(arrow.to);
  if (!p1 || !p2) return;

  const color = arrow.color === "err" ? "#ef4444" : "#10b981";
  const dx = p2[0] - p1[0];
  const dy = p2[1] - p1[1];
  const len = Math.hypot(dx, dy);
  if (len < 1) return;

  const ux = dx / len;
  const uy = dy / len;
  const startX = p1[0] + ux * 16;
  const startY = p1[1] + uy * 16;
  const endX = p2[0] - ux * 28;
  const endY = p2[1] - uy * 28;
  const markerId = `${svgId}-head-${arrow.color || "ok"}`;

  svg.innerHTML = `
    <defs>
      <marker id="${markerId}" markerWidth="6" markerHeight="6" refX="2.8" refY="3" orient="auto">
        <path d="M0,0.4 L5.4,3 L0,5.6 Z" fill="${color}" />
      </marker>
    </defs>
    <line x1="${startX}" y1="${startY}" x2="${endX}" y2="${endY}"
          stroke="${color}" stroke-width="15" stroke-linecap="round"
          stroke-opacity="0.88" marker-end="url(#${markerId})" />
  `;
}

function renderBoard2D(containerId, pieceMap, opts = {}) {
  const el = document.getElementById(containerId);
  el.innerHTML = "";
  const orientation = opts.orientation || "white_bottom";
  const lowConf = new Set(opts.lowConfSquares || []);
  const missingSqs = new Set(opts.missingSquares || []);
  const okSquares = new Set(opts.okSquares || []);
  const errSquares = new Set(opts.errSquares || []);
  const diffSquares = new Set(opts.diffSquares || []);
  const confMap = opts.squareConfidences || {};

  for (let rawR = 0; rawR < 8; rawR++) {
    for (let rawC = 0; rawC < 8; rawC++) {
      const [cr, cc] = gridToChessRC(rawR, rawC, orientation);
      const sqName = FILES[cc] + RANKS[cr];
      const div = document.createElement("div");
      div.className = "sq " + ((cr + cc) % 2 === 0 ? "light" : "dark");
      if (lowConf.has(sqName)) div.classList.add("low-conf");
      if (missingSqs.has(sqName) && !pieceMap[sqName]) div.classList.add("suspected-missing");
      if (okSquares.has(sqName)) div.classList.add("highlight-ok");
      if (errSquares.has(sqName)) div.classList.add("highlight-err");
      if (diffSquares.has(sqName)) div.classList.add("highlight-diff");
      if (opts.selectedSquare === sqName) div.classList.add("selected");

      const coord = document.createElement("span");
      coord.className = "coord";
      coord.textContent = sqName;
      div.appendChild(coord);

      const sym = pieceMap[sqName];
      if (sym && UNICODE_PIECES[sym]) {
        const sp = document.createElement("span");
        sp.className = sym === sym.toUpperCase() ? "piece-white" : "piece-black";
        sp.textContent = UNICODE_PIECES[sym];
        div.appendChild(sp);

        const confVal = confMap[sqName];
        const confTxt = typeof confVal === "number" ? ` (${(confVal * 100).toFixed(0)}%)` : "";
        div.title = `${sqName}: ${PIECE_VI[sym] || sym}${confTxt}`;
      } else {
        div.title = `${sqName}: Ô trống`;
      }

      if (opts.onSquareClick) {
        div.onclick = () => opts.onSquareClick(sqName);
      }
      el.appendChild(div);
    }
  }

  if (opts.arrowSvgId) {
    renderMoveArrowSvg(opts.arrowSvgId, opts.arrow || null, orientation);
  }
}

function renderReportItems(report, emptyOkText = "✅ Không phát hiện lỗi hay cảnh báo nào.") {
  if (!report || !report.all_items || report.all_items.length === 0) {
    return emptyOkText ? `<div class="alert alert-ok">${emptyOkText}</div>` : "";
  }
  return report.all_items.map((item) => {
    const cls = item.severity === "error" ? "alert-err" : (item.severity === "warning" ? "alert-warn" : "alert-info");
    const icon = item.severity === "error" ? "❌" : (item.severity === "warning" ? "⚠️" : "ℹ️");
    const sugg = item.suggestion ? `<span class="sugg">💡 ${item.suggestion}</span>` : "";
    return `<div class="alert ${cls}"><strong>${icon} ${item.title}</strong><br/>${item.message}${sugg}</div>`;
  }).join("");
}

function onBoardMethodChange() {
  singleManualCorners = null;
  closeCornerEditor();
  if (singleFile) runSingleAnalyze();
}

// ==================== TAB 1: NHẬN DIỆN BÀN CỜ ====================
async function runSingleAnalyze() {
  if (!singleFile) return alert("Vui lòng chọn hoặc kéo thả 1 ảnh bàn cờ trước!");
  const btn = document.getElementById("analyzeBtn");
  btn.disabled = true;
  btn.textContent = "⏳ Đang phân tích...";

  const fd = new FormData();
  fd.append("image", singleFile);
  fd.append("board_method", document.getElementById("boardMethodSelect").value);
  fd.append("board_conf", document.getElementById("bConf").value);
  fd.append("piece_conf", document.getElementById("pConf").value);
  if (singleManualCorners && singleManualCorners.length === 4) {
    fd.append("manual_corners", JSON.stringify(singleManualCorners));
  }

  try {
    const res = await fetch("/api/analyze", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Lỗi phân tích ảnh");

    singleLastData = data;
    const v = data.vision;
    singlePieceMap = { ...v.piece_map };
    singleSelectedSquare = null;

    document.getElementById("singleEmptyState").style.display = "none";
    document.getElementById("singleResultArea").style.display = "block";
    document.getElementById("cornerControlsBox").style.display = "block";

    const pill = document.getElementById("cornerModePill");
    const resetBtn = document.getElementById("resetAutoCornersBtn");
    if (v.corner_mode === "manual") {
      pill.textContent = "✋ Đang dùng 4 góc chỉnh tay";
      pill.className = "mode-pill manual";
      resetBtn.style.display = "inline-flex";
    } else {
      pill.textContent = "🤖 Đang dùng 4 góc tự động";
      pill.className = "mode-pill";
      resetBtn.style.display = "none";
    }

    const methodLabel = BOARD_METHOD_VI[v.board_method_used] || v.board_method_used || "Kết hợp AI + XLA";
    document.getElementById("singleSummaryPills").innerHTML = `
      <span class="mode-pill ${v.success ? "ok" : "err"}">${v.success ? "✅ Thành công" : "❌ Không tìm thấy bàn cờ"}</span>
      <span class="mode-pill">${methodLabel}</span>
      <span class="mode-pill">Quân cờ: ${v.piece_count}</span>
      <span class="mode-pill">${v.processing_ms} ms</span>
    `;

    document.getElementById("singleErrorBanner").innerHTML = v.success
      ? ""
      : `<div class="alert alert-err">❌ Không phát hiện được bàn cờ tự động. Bạn hãy bấm <strong>"✏️ Chỉnh nắn 4 góc bằng tay"</strong> ở cột bên trái để tự chọn 4 góc bàn cờ.</div>`;

    document.getElementById("singleImgAnnotated").src = data.images.annotated || "";
    document.getElementById("singleImgWarped").src = data.images.warped_grid || "";
    document.getElementById("singleBoardCard").style.display = v.success ? "block" : "none";

    if (v.success) {
      redrawSingleBoard2D();
      document.getElementById("singleReportArea").innerHTML = renderReportItems(v.report);
    }
  } catch (err) {
    document.getElementById("singleEmptyState").style.display = "none";
    document.getElementById("singleResultArea").style.display = "block";
    document.getElementById("singleErrorBanner").innerHTML = `<div class="alert alert-err">❌ ${err.message}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "🔍 Phân tích bàn cờ";
  }
}

function toggleSingleBoardOrientation() {
  singleSyncOrientation = !singleSyncOrientation;
  redrawSingleBoard2D();
}

function redrawSingleBoard2D() {
  const v = singleLastData ? singleLastData.vision : null;
  const photoOrient = (v && v.orientation_used) || "white_bottom";
  const displayOrient = singleSyncOrientation ? photoOrient : "white_bottom";

  document.getElementById("singleBoardOrientBadge").textContent = singleSyncOrientation
    ? `Khớp ảnh: ${ORIENT_VI[displayOrient] || displayOrient}`
    : "Góc chuẩn: Trắng ở DƯỚI";

  renderBoard2D("singleBoard2D", singlePieceMap, {
    orientation: displayOrient,
    lowConfSquares: v ? v.low_conf_squares : [],
    missingSquares: v ? (v.suspected_missing_squares || []) : [],
    squareConfidences: v ? (v.square_confidences || {}) : {},
    selectedSquare: singleSelectedSquare,
    onSquareClick: (sq) => {
      singleSelectedSquare = sq;
      document.getElementById("editSquareLabel").textContent = `Ô ${sq}:`;
      document.getElementById("editPieceSelect").value = singlePieceMap[sq] || "";
      redrawSingleBoard2D();
    },
  });
  document.getElementById("singleFenBox").textContent = "FEN: " + getSingleFullFen();
}

function applyManualEditSingle() {
  if (!singleSelectedSquare) return alert("Hãy bấm chọn 1 ô trên bàn cờ trước!");
  const val = document.getElementById("editPieceSelect").value;
  if (val) singlePieceMap[singleSelectedSquare] = val;
  else delete singlePieceMap[singleSelectedSquare];
  redrawSingleBoard2D();
}

// ==================== CHỈNH NẮN 4 GÓC (KÈM KÍNH LÚP 2.5x) ====================
function openCornerEditor() {
  if (!singleLastData || !singleLastData.images || !singleLastData.images.original) return;
  document.getElementById("cornerEditorBox").style.display = "block";
  document.getElementById("cornerEditorBox").scrollIntoView({ behavior: "smooth", block: "nearest" });

  const img = new Image();
  img.onload = () => {
    cornerImg = img;
    const v = singleLastData.vision;
    if (singleManualCorners && singleManualCorners.length === 4) {
      cornerPts = singleManualCorners.map((p) => [p[0], p[1]]);
    } else if (v.corners && v.corners.length === 4) {
      cornerPts = v.corners.map((p) => [p[0], p[1]]);
    } else {
      const m = 0.14;
      cornerPts = [
        [img.width * m, img.height * m],
        [img.width * (1 - m), img.height * m],
        [img.width * (1 - m), img.height * (1 - m)],
        [img.width * m, img.height * (1 - m)],
      ];
    }
    drawCornerCanvas();
  };
  img.src = singleLastData.images.original;
}

function closeCornerEditor() {
  const box = document.getElementById("cornerEditorBox");
  if (box) box.style.display = "none";
  draggingCornerIdx = -1;
}

function applyManualCorners() {
  if (cornerPts.length !== 4) return;
  singleManualCorners = cornerPts.map((p) => [Number(p[0].toFixed(1)), Number(p[1].toFixed(1))]);
  closeCornerEditor();
  runSingleAnalyze();
}

function resetAutoCorners() {
  singleManualCorners = null;
  closeCornerEditor();
  runSingleAnalyze();
}

function drawCornerCanvas() {
  const canvas = document.getElementById("cornerCanvas");
  if (!canvas || !cornerImg) return;
  cornerScale = Math.min(1.0, 760 / cornerImg.width, 480 / cornerImg.height);
  const cw = Math.max(120, Math.round(cornerImg.width * cornerScale));
  const ch = Math.max(120, Math.round(cornerImg.height * cornerScale));
  if (canvas.width !== cw || canvas.height !== ch) {
    canvas.width = cw;
    canvas.height = ch;
  }

  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, cw, ch);
  ctx.drawImage(cornerImg, 0, 0, cw, ch);

  const pts = cornerPts.map((p) => [p[0] * cornerScale, p[1] * cornerScale]);
  ctx.save();
  ctx.beginPath();
  pts.forEach((p, i) => (i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1])));
  ctx.closePath();
  ctx.fillStyle = "rgba(16, 185, 129, 0.14)";
  ctx.fill();
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = "#10b981";
  ctx.stroke();

  ctx.strokeStyle = "rgba(16, 185, 129, 0.45)";
  ctx.lineWidth = 1;
  for (let i = 1; i < 8; i++) {
    const t = i / 8;
    ctx.beginPath();
    ctx.moveTo(pts[0][0] + t * (pts[1][0] - pts[0][0]), pts[0][1] + t * (pts[1][1] - pts[0][1]));
    ctx.lineTo(pts[3][0] + t * (pts[2][0] - pts[3][0]), pts[3][1] + t * (pts[2][1] - pts[3][1]));
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(pts[0][0] + t * (pts[3][0] - pts[0][0]), pts[0][1] + t * (pts[3][1] - pts[0][1]));
    ctx.lineTo(pts[1][0] + t * (pts[2][0] - pts[1][0]), pts[1][1] + t * (pts[2][1] - pts[1][1]));
    ctx.stroke();
  }
  ctx.restore();

  pts.forEach((p, i) => {
    const active = i === draggingCornerIdx;
    ctx.beginPath();
    ctx.arc(p[0], p[1], active ? 11 : 9, 0, Math.PI * 2);
    ctx.fillStyle = CORNER_COLORS[i];
    ctx.fill();
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = "#fff";
    ctx.stroke();

    ctx.font = "bold 12px Inter, sans-serif";
    ctx.fillStyle = "#000";
    ctx.fillText(CORNER_LABELS[i], p[0] + 13, p[1] - 7);
    ctx.fillStyle = CORNER_COLORS[i];
    ctx.fillText(CORNER_LABELS[i], p[0] + 12, p[1] - 8);
  });

  // Kính lúp phóng đại 2.5× khi kéo góc
  if (draggingCornerIdx >= 0) {
    const [ox, oy] = cornerPts[draggingCornerIdx];
    const r = 60;
    const zoom = 2.5;
    const lx = pts[draggingCornerIdx][0] < cw * 0.5 ? cw - r - 14 : r + 14;
    const ly = r + 14;

    ctx.save();
    ctx.beginPath();
    ctx.arc(lx, ly, r, 0, Math.PI * 2);
    ctx.clip();
    const span = (r * 2) / zoom;
    ctx.drawImage(cornerImg, ox - span / 2, oy - span / 2, span, span, lx - r, ly - r, r * 2, r * 2);
    ctx.strokeStyle = "#ef4444";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(lx - 14, ly); ctx.lineTo(lx + 14, ly);
    ctx.moveTo(lx, ly - 14); ctx.lineTo(lx, ly + 14);
    ctx.stroke();
    ctx.restore();

    ctx.beginPath();
    ctx.arc(lx, ly, r, 0, Math.PI * 2);
    ctx.lineWidth = 3;
    ctx.strokeStyle = CORNER_COLORS[draggingCornerIdx];
    ctx.stroke();
  }
}

(function setupCornerCanvasEvents() {
  const canvas = document.getElementById("cornerCanvas");
  if (!canvas) return;
  const getCoords = (evt) => {
    const rect = canvas.getBoundingClientRect();
    return [
      (evt.clientX - rect.left) * (canvas.width / rect.width),
      (evt.clientY - rect.top) * (canvas.height / rect.height),
    ];
  };
  canvas.addEventListener("pointerdown", (e) => {
    if (!cornerImg || cornerPts.length !== 4) return;
    const [cx, cy] = getCoords(e);
    let best = -1, bestD = 26;
    cornerPts.forEach((p, idx) => {
      const d = Math.hypot(p[0] * cornerScale - cx, p[1] * cornerScale - cy);
      if (d < bestD) { bestD = d; best = idx; }
    });
    if (best >= 0) {
      draggingCornerIdx = best;
      canvas.setPointerCapture(e.pointerId);
      drawCornerCanvas();
    }
  });
  canvas.addEventListener("pointermove", (e) => {
    if (draggingCornerIdx < 0 || !cornerImg) return;
    const [cx, cy] = getCoords(e);
    cornerPts[draggingCornerIdx] = [
      Math.max(0, Math.min(cornerImg.width - 1, cx / cornerScale)),
      Math.max(0, Math.min(cornerImg.height - 1, cy / cornerScale)),
    ];
    drawCornerCanvas();
  });
  const end = () => { if (draggingCornerIdx >= 0) { draggingCornerIdx = -1; drawCornerCanvas(); } };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
})();

// ==================== TAB 2: KIỂM TRA NƯỚC ĐI (TÍCH HỢP ĐỦ CHỨC NĂNG 1) ====================
function onCmpBoardMethodChange() {
  cmpManualCornersBefore = null;
  cmpManualCornersAfter = null;
  closeCmpCornerEditor();
  if (cmpBeforeFile && cmpAfterFile && cmpLastData) {
    runCompareImages();
  }
}

function drawGenericCornerCanvas(canvasId, img, ptsRaw, draggingIdx) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !img) return 1.0;
  const scale = Math.min(1.0, 760 / img.width, 480 / img.height);
  const cw = Math.max(120, Math.round(img.width * scale));
  const ch = Math.max(120, Math.round(img.height * scale));
  if (canvas.width !== cw || canvas.height !== ch) {
    canvas.width = cw;
    canvas.height = ch;
  }

  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, cw, ch);
  ctx.drawImage(img, 0, 0, cw, ch);

  const pts = ptsRaw.map((p) => [p[0] * scale, p[1] * scale]);
  ctx.save();
  ctx.beginPath();
  pts.forEach((p, i) => (i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1])));
  ctx.closePath();
  ctx.fillStyle = "rgba(16, 185, 129, 0.14)";
  ctx.fill();
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = "#10b981";
  ctx.stroke();

  ctx.strokeStyle = "rgba(16, 185, 129, 0.45)";
  ctx.lineWidth = 1;
  for (let i = 1; i < 8; i++) {
    const t = i / 8;
    ctx.beginPath();
    ctx.moveTo(pts[0][0] + t * (pts[1][0] - pts[0][0]), pts[0][1] + t * (pts[1][1] - pts[0][1]));
    ctx.lineTo(pts[3][0] + t * (pts[2][0] - pts[3][0]), pts[3][1] + t * (pts[2][1] - pts[3][1]));
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(pts[0][0] + t * (pts[3][0] - pts[0][0]), pts[0][1] + t * (pts[3][1] - pts[0][1]));
    ctx.lineTo(pts[1][0] + t * (pts[2][0] - pts[1][0]), pts[1][1] + t * (pts[2][1] - pts[1][1]));
    ctx.stroke();
  }
  ctx.restore();

  pts.forEach((p, i) => {
    const active = i === draggingIdx;
    ctx.beginPath();
    ctx.arc(p[0], p[1], active ? 11 : 9, 0, Math.PI * 2);
    ctx.fillStyle = CORNER_COLORS[i];
    ctx.fill();
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = "#fff";
    ctx.stroke();
    ctx.font = "bold 12px Inter, sans-serif";
    ctx.fillStyle = "#000";
    ctx.fillText(CORNER_LABELS[i], p[0] + 13, p[1] - 7);
    ctx.fillStyle = CORNER_COLORS[i];
    ctx.fillText(CORNER_LABELS[i], p[0] + 12, p[1] - 8);
  });

  if (draggingIdx >= 0) {
    const [ox, oy] = ptsRaw[draggingIdx];
    const r = 60;
    const zoom = 2.5;
    const lx = pts[draggingIdx][0] < cw * 0.5 ? cw - r - 14 : r + 14;
    const ly = r + 14;
    ctx.save();
    ctx.beginPath();
    ctx.arc(lx, ly, r, 0, Math.PI * 2);
    ctx.clip();
    const span = (r * 2) / zoom;
    ctx.drawImage(img, ox - span / 2, oy - span / 2, span, span, lx - r, ly - r, r * 2, r * 2);
    ctx.strokeStyle = "#ef4444";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(lx - 14, ly); ctx.lineTo(lx + 14, ly);
    ctx.moveTo(lx, ly - 14); ctx.lineTo(lx, ly + 14);
    ctx.stroke();
    ctx.restore();
    ctx.beginPath();
    ctx.arc(lx, ly, r, 0, Math.PI * 2);
    ctx.lineWidth = 3;
    ctx.strokeStyle = CORNER_COLORS[draggingIdx];
    ctx.stroke();
  }
  return scale;
}

function drawCmpCornerCanvas() {
  cmpCornerScale = drawGenericCornerCanvas("cmpCornerCanvas", cmpCornerImg, cmpCornerPts, cmpDraggingIdx);
}

function openCmpCornerEditor(side) {
  if (!cmpLastData || !cmpLastData[side] || !cmpLastData[side].original) return;
  cmpEditingSide = side;
  const label = side === "before" ? "Ảnh 1 (Trước nước đi)" : "Ảnh 2 (Sau nước đi)";
  document.getElementById("cmpCornerEditorTitle").textContent = `✋ Kéo chỉnh 4 góc bàn cờ — ${label}`;
  const box = document.getElementById("cmpCornerEditorBox");
  box.style.display = "block";
  box.scrollIntoView({ behavior: "smooth", block: "nearest" });

  const img = new Image();
  img.onload = () => {
    cmpCornerImg = img;
    const saved = side === "before" ? cmpManualCornersBefore : cmpManualCornersAfter;
    const v = cmpLastData[side].vision;
    if (saved && saved.length === 4) {
      cmpCornerPts = saved.map((p) => [p[0], p[1]]);
    } else if (v && v.corners && v.corners.length === 4) {
      cmpCornerPts = v.corners.map((p) => [p[0], p[1]]);
    } else {
      const m = 0.14;
      cmpCornerPts = [
        [img.width * m, img.height * m],
        [img.width * (1 - m), img.height * m],
        [img.width * (1 - m), img.height * (1 - m)],
        [img.width * m, img.height * (1 - m)],
      ];
    }
    drawCmpCornerCanvas();
  };
  img.src = cmpLastData[side].original;
}

function closeCmpCornerEditor() {
  const box = document.getElementById("cmpCornerEditorBox");
  if (box) box.style.display = "none";
  cmpDraggingIdx = -1;
}

function applyCmpManualCorners() {
  if (!cmpEditingSide || cmpCornerPts.length !== 4) return;
  const pts = cmpCornerPts.map((p) => [Number(p[0].toFixed(1)), Number(p[1].toFixed(1))]);
  if (cmpEditingSide === "before") cmpManualCornersBefore = pts;
  else cmpManualCornersAfter = pts;
  closeCmpCornerEditor();
  runCompareImages();
}

function resetCmpAutoCorners(side) {
  if (side === "before") cmpManualCornersBefore = null;
  else cmpManualCornersAfter = null;
  closeCmpCornerEditor();
  if (cmpBeforeFile && cmpAfterFile) runCompareImages();
}

function resetCmpAutoCornersActive() {
  if (cmpEditingSide) resetCmpAutoCorners(cmpEditingSide);
}

(function setupCmpCornerCanvasEvents() {
  const canvas = document.getElementById("cmpCornerCanvas");
  if (!canvas) return;
  const getCoords = (evt) => {
    const rect = canvas.getBoundingClientRect();
    return [
      (evt.clientX - rect.left) * (canvas.width / rect.width),
      (evt.clientY - rect.top) * (canvas.height / rect.height),
    ];
  };
  canvas.addEventListener("pointerdown", (e) => {
    if (!cmpCornerImg || cmpCornerPts.length !== 4) return;
    const [cx, cy] = getCoords(e);
    let best = -1, bestD = 26;
    cmpCornerPts.forEach((p, idx) => {
      const d = Math.hypot(p[0] * cmpCornerScale - cx, p[1] * cmpCornerScale - cy);
      if (d < bestD) { bestD = d; best = idx; }
    });
    if (best >= 0) {
      cmpDraggingIdx = best;
      canvas.setPointerCapture(e.pointerId);
      drawCmpCornerCanvas();
    }
  });
  canvas.addEventListener("pointermove", (e) => {
    if (cmpDraggingIdx < 0 || !cmpCornerImg) return;
    const [cx, cy] = getCoords(e);
    cmpCornerPts[cmpDraggingIdx] = [
      Math.max(0, Math.min(cmpCornerImg.width - 1, cx / cmpCornerScale)),
      Math.max(0, Math.min(cmpCornerImg.height - 1, cy / cmpCornerScale)),
    ];
    drawCmpCornerCanvas();
  });
  const end = () => { if (cmpDraggingIdx >= 0) { cmpDraggingIdx = -1; drawCmpCornerCanvas(); } };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
})();

let cmpUserEdited2D = false;

function onCmpTurnChange() {
  if (cmpLastData && cmpLastData.before?.vision?.success && cmpLastData.after?.vision?.success) {
    validateMoveFrom2DBoards(!cmpUserEdited2D);
  }
}

function redrawCmp2DBoards() {
  const vb = cmpLastData?.before?.vision || null;
  const va = cmpLastData?.after?.vision || null;
  const orient = (vb && vb.orientation_used) || "white_bottom";

  // Tự động tô sáng mọi ô đang khác nhau giữa 2 bàn 2D để người dùng đối chiếu trong 1 giây!
  const allDiffSqs = [];
  for (const f of FILES) {
    for (const r of RANKS) {
      const sq = f + r;
      if ((cmpBeforeMap[sq] || null) !== (cmpAfterMap[sq] || null)) {
        allDiffSqs.push(sq);
      }
    }
  }

  const ma = cmpLastMoveAnalysis;
  const okSq = [], errSq = [];
  let arrow = null;
  if (ma) {
    if (ma.valid) {
      if (ma.from_square) okSq.push(ma.from_square);
      if (ma.to_square) okSq.push(ma.to_square);
      if (ma.from_square && ma.to_square) arrow = { from: ma.from_square, to: ma.to_square, color: "ok" };
    } else {
      if (ma.from_square) errSq.push(ma.from_square);
      if (ma.to_square) errSq.push(ma.to_square);
      if (ma.from_square && ma.to_square) arrow = { from: ma.from_square, to: ma.to_square, color: "err" };
    }
  }

  renderBoard2D("cmpBeforeBoard2D", cmpBeforeMap, {
    orientation: orient,
    diffSquares: allDiffSqs,
    okSquares: ma && ma.valid && ma.from_square ? [ma.from_square] : [],
    errSquares: ma && !ma.valid && ma.from_square ? [ma.from_square] : [],
    squareConfidences: vb ? (vb.square_confidences || {}) : {},
    selectedSquare: cmpBeforeSelectedSq,
    onSquareClick: (sq) => {
      cmpBeforeSelectedSq = sq;
      document.getElementById("cmpBeforeEditLabel").textContent = `Bàn 1 · Ô ${sq}:`;
      document.getElementById("cmpBeforeEditSelect").value = cmpBeforeMap[sq] || "";
      redrawCmp2DBoards();
    },
  });

  renderBoard2D("cmpBoard2D", cmpAfterMap, {
    orientation: orient,
    diffSquares: allDiffSqs,
    okSquares: okSq,
    errSquares: errSq,
    squareConfidences: va ? (va.square_confidences || {}) : {},
    selectedSquare: cmpAfterSelectedSq,
    arrowSvgId: "cmpBoardSvg",
    arrow,
    onSquareClick: (sq) => {
      cmpAfterSelectedSq = sq;
      document.getElementById("cmpAfterEditLabel").textContent = `Bàn 2 · Ô ${sq}:`;
      document.getElementById("cmpAfterEditSelect").value = cmpAfterMap[sq] || "";
      redrawCmp2DBoards();
    },
  });

  // Cập nhật xong 2 bàn cờ 2D (không cần hiển thị khung FEN thừa trên Tab 2)
}

function renderCmpVerdict(ma) {
  cmpLastMoveAnalysis = ma;
  if (!ma) {
    document.getElementById("cmpVerdict").innerHTML =
      `<div class="alert alert-err">❌ Không thể xét luật vì 1 trong 2 ảnh chưa nhận diện được bàn cờ. Bạn hãy bấm <strong>"✏️ 4 góc Ảnh 1 / Ảnh 2"</strong> để căn tay lại!</div>`;
  } else if (ma.valid) {
    document.getElementById("cmpVerdict").innerHTML =
      `<div class="alert alert-ok"><strong>✅ NƯỚC ĐI HỢP LỆ [${ma.move_san}]</strong><br/>${ma.reason_vi}</div>` +
      renderReportItems(ma.report, "");
  } else {
    document.getElementById("cmpVerdict").innerHTML =
      `<div class="alert alert-err"><strong>🚨 NƯỚC ĐI KHÔNG HỢP LỆ (${ma.status_code})</strong><br/>${ma.reason_vi}</div>` +
      renderReportItems(ma.report, "");
  }
  redrawCmp2DBoards();
}

async function validateMoveFrom2DBoards(useAbsdiff = false) {
  try {
    const res = await fetch("/api/validate-move-2d", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        before_map: cmpBeforeMap,
        after_map: cmpAfterMap,
        turn: document.getElementById("cmpTurn").value,
        use_absdiff: useAbsdiff,
        pixel_diff_scores: useAbsdiff && cmpLastData ? cmpLastData.pixel_diff_scores : null,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Lỗi kiểm tra luật cờ");
    renderCmpVerdict(data.move_analysis);
  } catch (err) {
    document.getElementById("cmpVerdict").innerHTML = `<div class="alert alert-err">❌ ${err.message}</div>`;
  }
}

async function applyCmpManualEdit(side) {
  if (side === "before") {
    if (!cmpBeforeSelectedSq) return alert("Hãy bấm chọn 1 ô trên Bàn 1 trước!");
    const val = document.getElementById("cmpBeforeEditSelect").value;
    if (val) cmpBeforeMap[cmpBeforeSelectedSq] = val;
    else delete cmpBeforeMap[cmpBeforeSelectedSq];
  } else {
    if (!cmpAfterSelectedSq) return alert("Hãy bấm chọn 1 ô trên Bàn 2 trước!");
    const val = document.getElementById("cmpAfterEditSelect").value;
    if (val) cmpAfterMap[cmpAfterSelectedSq] = val;
    else delete cmpAfterMap[cmpAfterSelectedSq];
  }
  cmpUserEdited2D = true;
  // Xét luật trực tiếp 100% theo đúng 2 bàn 2D sau khi người dùng vừa chỉnh sửa
  await validateMoveFrom2DBoards(false);
}

async function runCompareImages() {
  if (!cmpBeforeFile || !cmpAfterFile) {
    return alert("Vui lòng chọn đủ Ảnh 1 (Trước) và Ảnh 2 (Sau)!");
  }
  const btn = document.getElementById("cmpRunBtn");
  btn.disabled = true;
  btn.textContent = "⏳ Đang kiểm tra nước đi...";

  const fd = new FormData();
  fd.append("image_before", cmpBeforeFile);
  fd.append("image_after", cmpAfterFile);
  fd.append("board_method", document.getElementById("cmpBoardMethodSelect").value);
  fd.append("turn", document.getElementById("cmpTurn").value);
  fd.append("board_conf", document.getElementById("cmpBConf").value);
  fd.append("piece_conf", document.getElementById("cmpPConf").value);
  if (cmpManualCornersBefore && cmpManualCornersBefore.length === 4) {
    fd.append("manual_corners_before", JSON.stringify(cmpManualCornersBefore));
  }
  if (cmpManualCornersAfter && cmpManualCornersAfter.length === 4) {
    fd.append("manual_corners_after", JSON.stringify(cmpManualCornersAfter));
  }

  try {
    const res = await fetch("/api/compare-images", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Lỗi chuẩn hóa 2 ảnh");

    cmpLastData = data;
    const vb = data.before.vision;
    const va = data.after.vision;
    cmpBeforeMap = cmpLockedBeforeMap ? { ...cmpLockedBeforeMap } : { ...(vb.piece_map || {}) };
    cmpAfterMap = { ...(va.piece_map || {}) };
    cmpBeforeSelectedSq = null;
    cmpAfterSelectedSq = null;
    cmpUserEdited2D = Boolean(cmpLockedBeforeMap);

    document.getElementById("cmpResultCard").style.display = "block";
    document.getElementById("cmpImgBeforeAnnotated").src = data.before.annotated || "";
    document.getElementById("cmpImgBefore").src = data.before.warped_grid || data.before.annotated || "";
    document.getElementById("cmpImgAfterAnnotated").src = data.after.annotated || "";
    document.getElementById("cmpImgAfter").src = data.after.warped_grid || data.after.annotated || "";

    document.getElementById("cmpResetBeforeBtn").style.display = vb.corner_mode === "manual" ? "inline-flex" : "none";
    document.getElementById("cmpResetAfterBtn").style.display = va.corner_mode === "manual" ? "inline-flex" : "none";

    const pillsFor = (v) => `
      <span class="mode-pill ${v.success ? "ok" : "err"}">${v.success ? "✅ OK" : "❌ Lỗi"}</span>
      <span class="mode-pill">${v.piece_count} quân</span>
    `;
    document.getElementById("cmpBeforePills").innerHTML = pillsFor(vb);
    document.getElementById("cmpAfterPills").innerHTML = pillsFor(va);
    syncCompareStepUI();

    // Nếu Bàn 1 đang khóa bản sửa tay từ bước cập nhật trước -> xét luật trực tiếp theo 2 bàn 2D luôn!
    if (cmpLockedBeforeMap) {
      await validateMoveFrom2DBoards(false);
    } else {
      renderCmpVerdict(data.move_analysis);
    }
  } catch (err) {
    document.getElementById("cmpResultCard").style.display = "block";
    document.getElementById("cmpVerdict").innerHTML = `<div class="alert alert-err">❌ ${err.message}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "⚖️ Kiểm tra nước đi";
  }
}

// ==================== WEBCAM & CAMERA IP (TAB 1 & TAB 2) ====================
const IP_CAM_STORAGE_KEY = "chess_vision_ipcam_url";

const camState = {
  activeMode: null, // "single" | "compare" | null
  source: { single: "local", compare: "local" }, // "local" | "ip"
  stream: null,
  ipConnected: false,
  ipUrl: "",
  ipPreviewTimer: null,
  ipLastBlob: null,
  liveRunning: false,
  liveBusy: false,
  liveTimer: null,
};

function _camIds(mode) {
  return mode === "single"
    ? {
        box: "singleCamBox",
        video: "singleCamVideo",
        ipImg: "singleIpImg",
        ipBar: "singleIpBar",
        ipInput: "singleIpUrl",
        srcLocalBtn: "singleSrcLocalBtn",
        srcIpBtn: "singleSrcIpBtn",
        select: "singleCamSelect",
        refreshBtn: "singleCamRefreshBtn",
        status: "singleCamStatus",
        toggleBtn: "singleCamToggleBtn",
      }
    : {
        box: "cmpCamBox",
        video: "cmpCamVideo",
        ipImg: "cmpIpImg",
        ipBar: "cmpIpBar",
        ipInput: "cmpIpUrl",
        srcLocalBtn: "cmpSrcLocalBtn",
        srcIpBtn: "cmpSrcIpBtn",
        select: "cmpCamSelect",
        refreshBtn: "cmpCamRefreshBtn",
        status: "cmpCamStatus",
        toggleBtn: "cmpCamToggleBtn",
      };
}

// Khôi phục sẵn URL Camera IP gần nhất (nếu có)
(function initSavedIpCamUrls() {
  try {
    const saved = localStorage.getItem(IP_CAM_STORAGE_KEY) || "";
    if (saved) {
      const i1 = document.getElementById("singleIpUrl");
      const i2 = document.getElementById("cmpIpUrl");
      if (i1) i1.value = saved;
      if (i2) i2.value = saved;
    }
  } catch {
    // ignore storage errors
  }
})();

function _stopIpPreviewLoop() {
  camState.ipConnected = false;
  if (camState.ipPreviewTimer) {
    clearTimeout(camState.ipPreviewTimer);
    camState.ipPreviewTimer = null;
  }
}

async function _populateCameraDevices(selectId, activeDeviceId = "") {
  const sel = document.getElementById(selectId);
  if (!sel || !navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter((d) => d.kind === "videoinput");
    sel.innerHTML = "";
    cams.forEach((d, idx) => {
      const opt = document.createElement("option");
      opt.value = d.deviceId;
      opt.textContent = d.label || `Camera ${idx + 1}`;
      if (activeDeviceId && d.deviceId === activeDeviceId) opt.selected = true;
      sel.appendChild(opt);
    });
    sel.style.display = cams.length > 0 ? "inline-block" : "none";
  } catch {
    sel.style.display = "none";
  }
}

async function refreshCameraList(mode) {
  const ids = _camIds(mode);
  const track = camState.stream ? camState.stream.getVideoTracks()[0] : null;
  const activeId = track && track.getSettings ? track.getSettings().deviceId || "" : "";
  await _populateCameraDevices(ids.select, activeId);
  const statusEl = document.getElementById(ids.status);
  if (statusEl) statusEl.textContent = "🔄 Đã làm mới danh sách camera!";
}

function _applyCameraSourceUI(mode) {
  const ids = _camIds(mode);
  const src = camState.source[mode];
  const isIp = src === "ip";
  document.getElementById(ids.srcLocalBtn).classList.toggle("active", !isIp);
  document.getElementById(ids.srcIpBtn).classList.toggle("active", isIp);
  document.getElementById(ids.ipBar).style.display = isIp ? "flex" : "none";
  document.getElementById(ids.video).style.display = isIp ? "none" : "block";
  document.getElementById(ids.ipImg).style.display = isIp ? "block" : "none";
  document.getElementById(ids.select).style.display = isIp ? "none" : "inline-block";
  document.getElementById(ids.refreshBtn).style.display = isIp ? "none" : "inline-flex";
}

function setCameraSource(mode, src) {
  stopSingleLiveScan();
  _stopIpPreviewLoop();
  if (camState.stream) {
    camState.stream.getTracks().forEach((t) => t.stop());
    camState.stream = null;
  }
  camState.source[mode] = src;
  camState.activeMode = mode;
  _applyCameraSourceUI(mode);

  const ids = _camIds(mode);
  if (src === "local") {
    startWebcam(mode);
  } else {
    const saved = document.getElementById(ids.ipInput).value.trim();
    if (saved) {
      connectIpCamera(mode);
    } else {
      document.getElementById(ids.status).textContent = "🌐 Dán link Camera IP (http://... hoặc rtsp://...) rồi bấm Kết nối.";
    }
  }
}

async function _fetchIpCamBlob(url) {
  const res = await fetch(`/api/ipcam/snapshot?url=${encodeURIComponent(url)}&t=${Date.now()}`, {
    cache: "no-store",
  });
  if (!res.ok) {
    let msg = "Không lấy được hình từ Camera IP";
    try {
      const j = await res.json();
      if (j && j.detail) msg = j.detail;
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  return await res.blob();
}

async function _ipPreviewTick(mode) {
  if (!camState.ipConnected || camState.activeMode !== mode || camState.source[mode] !== "ip") return;
  const ids = _camIds(mode);
  const imgEl = document.getElementById(ids.ipImg);
  try {
    const blob = await _fetchIpCamBlob(camState.ipUrl);
    if (!camState.ipConnected || camState.activeMode !== mode) return;
    camState.ipLastBlob = blob;
    const oldUrl = imgEl.dataset.blobUrl;
    const newUrl = URL.createObjectURL(blob);
    imgEl.src = newUrl;
    imgEl.dataset.blobUrl = newUrl;
    if (oldUrl) URL.revokeObjectURL(oldUrl);
    if (!camState.liveRunning) {
      document.getElementById(ids.status).textContent = "✅ Đang kết nối Camera IP trực tiếp";
    }
  } catch (err) {
    document.getElementById(ids.status).textContent = "❌ " + err.message;
    camState.ipConnected = false;
    return;
  }
  if (camState.ipConnected) {
    camState.ipPreviewTimer = setTimeout(() => _ipPreviewTick(mode), 450);
  }
}

async function connectIpCamera(mode) {
  _stopIpPreviewLoop();
  const ids = _camIds(mode);
  const url = (document.getElementById(ids.ipInput).value || "").trim();
  if (!url) {
    document.getElementById(ids.status).textContent = "❌ Vui lòng nhập URL Camera IP trước (VD: http://192.168.1.10:8080/shot.jpg).";
    return;
  }
  // Đồng bộ URL giữa Tab 1 và Tab 2 + lưu localStorage
  try {
    localStorage.setItem(IP_CAM_STORAGE_KEY, url);
  } catch {
    // ignore
  }
  const otherInput = document.getElementById(mode === "single" ? "cmpIpUrl" : "singleIpUrl");
  if (otherInput) otherInput.value = url;

  camState.activeMode = mode;
  camState.ipUrl = url;
  camState.ipLastBlob = null;
  camState.ipConnected = true;
  document.getElementById(ids.status).textContent = "⏳ Đang kết nối tới Camera IP...";
  await _ipPreviewTick(mode);
}

async function startWebcam(mode, deviceId = "") {
  if (camState.activeMode && camState.activeMode !== mode) {
    stopWebcam(camState.activeMode);
  } else if (camState.stream) {
    camState.stream.getTracks().forEach((t) => t.stop());
    camState.stream = null;
  }
  _stopIpPreviewLoop();

  const ids = _camIds(mode);
  const box = document.getElementById(ids.box);
  const video = document.getElementById(ids.video);
  const statusEl = document.getElementById(ids.status);
  const toggleBtn = document.getElementById(ids.toggleBtn);

  box.style.display = "block";
  camState.activeMode = mode;
  if (mode === "single") {
    const empty = document.getElementById("singleEmptyState");
    if (empty) empty.style.display = "none";
  }
  if (toggleBtn) toggleBtn.textContent = "⏹️ Tắt Webcam";
  _applyCameraSourceUI(mode);

  // Nếu người dùng đang chọn chế độ Camera IP thì mở thẳng chế độ Camera IP
  if (camState.source[mode] === "ip") {
    const saved = (document.getElementById(ids.ipInput).value || "").trim();
    if (saved) await connectIpCamera(mode);
    else statusEl.textContent = "🌐 Dán link Camera IP (http://... hoặc rtsp://...) rồi bấm Kết nối.";
    return;
  }

  statusEl.textContent = "Đang xin quyền truy cập camera...";
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    statusEl.textContent = "❌ Trình duyệt không hỗ trợ Webcam (hãy mở bằng Chrome/Safari tại http://127.0.0.1:8000 hoặc dùng tab 🌐 Camera IP).";
    return;
  }

  // Reset sạch thẻ <video> trước khi gán stream mới (tránh lỗi màn hình đen khi đổi camera trên macOS!)
  try {
    video.pause();
    video.srcObject = null;
  } catch {
    // ignore
  }
  video.muted = true;
  video.playsInline = true;
  video.autoplay = true;

  // Thử mở camera với ràng buộc nhẹ (không ép facingMode trên Mac/iPhone Continuity Camera -> tránh lỗi luồng đen!)
  const tryConstraints = deviceId
    ? [{ deviceId: { exact: deviceId } }, { deviceId: { ideal: deviceId } }]
    : [{ width: { ideal: 1280 }, height: { ideal: 720 } }, true];

  let stream = null;
  let lastErr = null;
  for (const vc of tryConstraints) {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: vc, audio: false });
      break;
    } catch (e) {
      lastErr = e;
    }
  }

  if (!stream) {
    statusEl.textContent = `❌ Không mở được camera: ${(lastErr && (lastErr.message || lastErr.name)) || "Từ chối quyền"}. Hãy kiểm tra quyền Camera trong macOS Settings hoặc mở bằng Chrome/Safari.`;
    return;
  }

  try {
    camState.stream = stream;
    video.srcObject = stream;
    await new Promise((resolve) => {
      if (video.readyState >= 1 && video.videoWidth > 0) return resolve();
      const onMeta = () => {
        video.removeEventListener("loadedmetadata", onMeta);
        resolve();
      };
      video.addEventListener("loadedmetadata", onMeta);
      setTimeout(resolve, 1800);
    });
    await video.play();

    const track = stream.getVideoTracks()[0];
    const settings = track && track.getSettings ? track.getSettings() : {};
    const label = (track && track.label) || "Camera";
    await _populateCameraDevices(ids.select, settings.deviceId || deviceId);

    const updateCamDiagnostics = () => {
      if (camState.stream !== stream) return;
      const vw = video.videoWidth || 0;
      const vh = video.videoHeight || 0;
      if (vw === 0 || vh === 0 || (track && track.muted)) {
        statusEl.textContent = `⚠️ Đang chọn "${label}" nhưng chưa có hình (màn đen). Thử: 1) Chuyển sang camera khác ở ô chọn (tránh "Desk View"), 2) Khóa/mở lại iPhone hoặc cắm cáp USB, 3) Mở http://127.0.0.1:8000 bằng Chrome/Safari và cấp quyền Camera trong Cài đặt macOS.`;
      } else {
        statusEl.textContent = `✅ ${label} (${vw}×${vh})`;
      }
    };

    updateCamDiagnostics();
    setTimeout(updateCamDiagnostics, 1500);
    if (track) {
      track.onunmute = updateCamDiagnostics;
      track.onmute = updateCamDiagnostics;
    }
  } catch (err) {
    statusEl.textContent = `❌ Lỗi phát hình camera: ${err.message || err.name}. Hãy thử mở bằng Chrome/Safari tại http://127.0.0.1:8000.`;
  }
}

function stopWebcam(mode) {
  stopSingleLiveScan();
  _stopIpPreviewLoop();
  if (camState.stream) {
    camState.stream.getTracks().forEach((t) => t.stop());
    camState.stream = null;
  }
  const ids = _camIds(mode);
  const box = document.getElementById(ids.box);
  const video = document.getElementById(ids.video);
  const toggleBtn = document.getElementById(ids.toggleBtn);
  if (video) video.srcObject = null;
  if (box) box.style.display = "none";
  if (toggleBtn) toggleBtn.textContent = "🎥 Mở Webcam";
  if (camState.activeMode === mode) camState.activeMode = null;
}

function stopAllWebcams() {
  if (camState.activeMode) stopWebcam(camState.activeMode);
}

function toggleWebcam(mode) {
  const ids = _camIds(mode);
  const box = document.getElementById(ids.box);
  if (camState.activeMode === mode && box && box.style.display !== "none") {
    stopWebcam(mode);
  } else {
    startWebcam(mode);
  }
}

function switchWebcamDevice(mode) {
  const ids = _camIds(mode);
  const sel = document.getElementById(ids.select);
  if (sel && sel.value) startWebcam(mode, sel.value);
}

async function _captureCurrentCameraFile(mode, filename) {
  const ids = _camIds(mode);
  if (camState.source[mode] === "ip") {
    const url = (document.getElementById(ids.ipInput).value || "").trim();
    if (!url) throw new Error("Hãy nhập URL Camera IP trước khi chụp!");
    const blob = await _fetchIpCamBlob(url);
    return new File([blob], filename, { type: "image/jpeg" });
  }
  return new Promise((resolve, reject) => {
    const video = document.getElementById(ids.video);
    if (!video || !video.videoWidth || !video.videoHeight) {
      return reject(new Error("Camera chưa sẵn sàng khung hình."));
    }
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(
      (blob) => {
        if (!blob) return reject(new Error("Không thể chụp ảnh từ camera."));
        resolve(new File([blob], filename, { type: "image/jpeg" }));
      },
      "image/jpeg",
      0.92
    );
  });
}

async function captureSingleFromWebcam() {
  try {
    const ts = new Date().toLocaleTimeString("vi-VN", { hour12: false }).replaceAll(":", "");
    const f = await _captureCurrentCameraFile("single", `camera_${ts}.jpg`);
    singleFile = f;
    singleManualCorners = null;
    closeCornerEditor();
    document.getElementById("singleDropText").textContent = "✅ " + f.name;
    await runSingleAnalyze();
  } catch (err) {
    document.getElementById("singleCamStatus").textContent = "❌ " + err.message;
  }
}

function stopSingleLiveScan() {
  camState.liveRunning = false;
  if (camState.liveTimer) {
    clearTimeout(camState.liveTimer);
    camState.liveTimer = null;
  }
  const btn = document.getElementById("singleCamLiveBtn");
  if (btn) {
    btn.textContent = "🔴 Quét trực tiếp (Live)";
    btn.classList.remove("btn-live-active");
  }
}

async function _runSingleLiveLoop() {
  const ready =
    camState.activeMode === "single" &&
    ((camState.source.single === "local" && camState.stream) ||
      (camState.source.single === "ip" && camState.ipConnected));
  if (!camState.liveRunning || !ready) {
    stopSingleLiveScan();
    return;
  }
  if (!camState.liveBusy) {
    camState.liveBusy = true;
    try {
      const f = await _captureCurrentCameraFile("single", "camera_live.jpg");
      singleFile = f;
      singleManualCorners = null;
      document.getElementById("singleDropText").textContent =
        camState.source.single === "ip" ? "🔴 Live Camera IP" : "🔴 Live Webcam";
      await runSingleAnalyze();
    } catch {
      // bỏ qua frame lỗi tạm thời
    } finally {
      camState.liveBusy = false;
    }
  }
  if (camState.liveRunning) {
    camState.liveTimer = setTimeout(_runSingleLiveLoop, 900);
  }
}

function toggleSingleLiveScan() {
  const ready =
    camState.activeMode === "single" &&
    ((camState.source.single === "local" && camState.stream) ||
      (camState.source.single === "ip" && camState.ipConnected));
  if (!ready) {
    document.getElementById("singleCamStatus").textContent = "❌ Hãy kết nối Webcam hoặc Camera IP trước khi bật Live!";
    return;
  }
  if (camState.liveRunning) {
    stopSingleLiveScan();
    document.getElementById("singleCamStatus").textContent = "✅ Đã dừng quét trực tiếp";
    return;
  }
  camState.liveRunning = true;
  const btn = document.getElementById("singleCamLiveBtn");
  if (btn) {
    btn.textContent = "⏹️ Dừng quét Live";
    btn.classList.add("btn-live-active");
  }
  document.getElementById("singleCamStatus").textContent = "🔴 Đang quét bàn cờ trực tiếp (~1.5s/khung)...";
  _runSingleLiveLoop();
}

async function captureCompareFromWebcam(side) {
  try {
    const ts = new Date().toLocaleTimeString("vi-VN", { hour12: false }).replaceAll(":", "");
    const f = await _captureCurrentCameraFile("compare", `camera_${side}_${ts}.jpg`);
    if (side === "before") {
      cmpBeforeFile = f;
      cmpManualCornersBefore = null;
      cmpLockedBeforeMap = null;
      document.getElementById("cmpBeforeText").textContent = `✅ Ảnh ${cmpStepIndex} (Camera ${ts})`;
      showPreviewThumb(f, "cmpBeforePreview", "cmpBeforeIcon");
      document.getElementById("cmpCamStatus").textContent = `✅ Đã chụp Ảnh ${cmpStepIndex} — hãy đi 1 nước cờ rồi bấm Chụp Ảnh ${cmpStepIndex + 1}!`;
    } else {
      cmpAfterFile = f;
      cmpManualCornersAfter = null;
      document.getElementById("cmpAfterText").textContent = `✅ Ảnh ${cmpStepIndex + 1} (Camera ${ts})`;
      showPreviewThumb(f, "cmpAfterPreview", "cmpAfterIcon");
      syncCompareStepUI();
      if (cmpBeforeFile) {
        document.getElementById("cmpCamStatus").textContent = "⚖️ Đã chụp đủ 2 ảnh — đang kiểm tra nước đi...";
        await runCompareImages();
        document.getElementById("cmpCamStatus").textContent = `✅ Xong nước ${cmpStepIndex}! Bấm 'Cập nhật bàn cờ' để check tiếp Ảnh ${cmpStepIndex + 2}.`;
      } else {
        document.getElementById("cmpCamStatus").textContent = `✅ Đã chụp Ảnh ${cmpStepIndex + 1} — hãy chụp thêm Ảnh ${cmpStepIndex} trước!`;
      }
    }
  } catch (err) {
    document.getElementById("cmpCamStatus").textContent = "❌ " + err.message;
  }
}

function syncCompareStepUI() {
  const n1 = cmpStepIndex;
  const n2 = cmpStepIndex + 1;
  const n3 = cmpStepIndex + 2;

  const lbl1 = document.getElementById("cmpBeforeLabel");
  const lbl2 = document.getElementById("cmpAfterLabel");
  if (lbl1) lbl1.textContent = `Ảnh ${n1} — Trước nước đi`;
  if (lbl2) lbl2.textContent = `Ảnh ${n2} — Sau nước đi`;

  const bt1 = document.getElementById("cmpBeforeBoardTitle");
  const bt2 = document.getElementById("cmpAfterBoardTitle");
  if (bt1) bt1.textContent = `Bàn cờ 2D — Ảnh ${n1} (Trước)`;
  if (bt2) bt2.textContent = `Bàn cờ 2D — Ảnh ${n2} (Sau)`;

  const rh = document.getElementById("cmpResultHeading");
  if (rh) rh.textContent = `Kết quả kiểm tra nước đi (Ảnh ${n1} → Ảnh ${n2})`;

  const upFooterBtn = document.getElementById("cmpUpdateBoardBtn");
  const upResultBtn = document.getElementById("cmpUpdateResultBtn");
  const upCamBtn = document.getElementById("cmpPromoteBtn");
  const resetBtn = document.getElementById("cmpResetStepBtn");

  const hasAfter = Boolean(cmpAfterFile);
  if (upFooterBtn) {
    upFooterBtn.style.display = hasAfter ? "inline-flex" : "none";
    upFooterBtn.textContent = `⏭️ Cập nhật bàn cờ (Ảnh ${n2} → check Ảnh ${n3})`;
  }
  if (upResultBtn) {
    upResultBtn.style.display = hasAfter ? "inline-flex" : "none";
    upResultBtn.textContent = `⏭️ Cập nhật bàn cờ → Check Ảnh ${n3}`;
  }
  if (upCamBtn) {
    upCamBtn.style.display = hasAfter ? "inline-flex" : "none";
    upCamBtn.textContent = `⏭️ Cập nhật bàn cờ (Ảnh ${n2} → Ảnh ${n3})`;
  }
  if (resetBtn) {
    resetBtn.style.display = cmpStepIndex > 1 || cmpMoveHistory.length > 0 ? "inline-flex" : "none";
  }

  const bar = document.getElementById("cmpMoveHistoryBar");
  if (bar) {
    if (cmpMoveHistory.length === 0) {
      bar.style.display = "none";
      bar.innerHTML = "";
    } else {
      bar.style.display = "flex";
      const chips = cmpMoveHistory
        .map((m, idx) => `<span class="move-chip">${idx + 1}. ${m}</span>`)
        .join("<span>→</span>");
      bar.innerHTML = `<strong>♟ Đã cập nhật:</strong> ${chips}`;
    }
  }
}

function promoteAfterToBefore() {
  if (!cmpAfterFile) {
    return alert(`Vui lòng chọn hoặc chụp Ảnh ${cmpStepIndex + 1} trước khi cập nhật bàn cờ!`);
  }
  // Ghi lại nước đi vừa kiểm tra hợp lệ vào chuỗi lịch sử mini
  if (cmpLastMoveAnalysis && cmpLastMoveAnalysis.valid && cmpLastMoveAnalysis.move_san) {
    cmpMoveHistory.push(cmpLastMoveAnalysis.move_san);
    // Nếu đang chọn cố định lượt (Trắng/Đen), tự đảo lượt sang bên đối phương cho nước kế tiếp
    const turnSel = document.getElementById("cmpTurn");
    if (turnSel && turnSel.value === "w") turnSel.value = "b";
    else if (turnSel && turnSel.value === "b") turnSel.value = "w";
  } else {
    cmpMoveHistory.push(`Ảnh ${cmpStepIndex}→${cmpStepIndex + 1}`);
  }

  // Giữ nguyên Ảnh 2 (cùng 4 góc chỉnh tay & bàn cờ 2D đã chỉnh sửa nếu có) làm Ảnh trước mới!
  cmpBeforeFile = cmpAfterFile;
  cmpManualCornersBefore = cmpManualCornersAfter ? cmpManualCornersAfter.map((p) => [...p]) : null;
  cmpLockedBeforeMap = cmpUserEdited2D && Object.keys(cmpAfterMap).length > 0 ? { ...cmpAfterMap } : null;

  cmpAfterFile = null;
  cmpManualCornersAfter = null;
  cmpLastMoveAnalysis = null;
  cmpStepIndex += 1;

  // Reset input file Ảnh sau để có thể chọn lại bất kỳ ảnh nào
  const inpAfter = document.getElementById("cmpAfterFile");
  if (inpAfter) inpAfter.value = "";

  closeCmpCornerEditor();
  document.getElementById("cmpBeforeText").textContent =
    `✅ Ảnh ${cmpStepIndex} (đã cập nhật từ nước trước${cmpLockedBeforeMap ? " · giữ bản sửa 2D" : ""})`;
  showPreviewThumb(cmpBeforeFile, "cmpBeforePreview", "cmpBeforeIcon");

  document.getElementById("cmpAfterText").textContent = `Nhấp hoặc kéo thả Ảnh ${cmpStepIndex + 1} vào đây`;
  showPreviewThumb(null, "cmpAfterPreview", "cmpAfterIcon");

  syncCompareStepUI();

  const camSt = document.getElementById("cmpCamStatus");
  if (camSt && camState.activeMode === "compare") {
    camSt.textContent = `⏭️ Đã cập nhật Ảnh ${cmpStepIndex} làm bàn cờ hiện tại — hãy tải hoặc chụp Ảnh ${cmpStepIndex + 1}!`;
  }
  const afterDrop = document.getElementById("cmpAfterDrop");
  if (afterDrop) afterDrop.scrollIntoView({ behavior: "smooth", block: "center" });
}

function resetCompareSequence() {
  cmpStepIndex = 1;
  cmpMoveHistory = [];
  cmpLockedBeforeMap = null;
  cmpBeforeFile = null;
  cmpAfterFile = null;
  cmpManualCornersBefore = null;
  cmpManualCornersAfter = null;
  cmpLastData = null;
  cmpLastMoveAnalysis = null;
  cmpBeforeMap = {};
  cmpAfterMap = {};

  const i1 = document.getElementById("cmpBeforeFile");
  const i2 = document.getElementById("cmpAfterFile");
  if (i1) i1.value = "";
  if (i2) i2.value = "";

  document.getElementById("cmpBeforeText").textContent = "Nhấp hoặc kéo thả Ảnh 1 vào đây";
  document.getElementById("cmpAfterText").textContent = "Nhấp hoặc kéo thả Ảnh 2 vào đây";
  showPreviewThumb(null, "cmpBeforePreview", "cmpBeforeIcon");
  showPreviewThumb(null, "cmpAfterPreview", "cmpAfterIcon");
  document.getElementById("cmpResultCard").style.display = "none";
  closeCmpCornerEditor();
  syncCompareStepUI();
}

window.addEventListener("beforeunload", stopAllWebcams);
