"""Bộ phân tích luật cờ vua đầy đủ (6 loại quân + nhập thành, phong cấp, bắt tốt qua đường,
chiếu/chiếu hết/hòa) và suy luận nước đi từ sự thay đổi giữa 2 trạng thái bàn cờ.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import chess

from .error_handler import ErrorReport
from .vision_pipeline import FEN_TO_VI


PIECE_TYPE_VI = {
    chess.PAWN: "Tốt",
    chess.KNIGHT: "Mã",
    chess.BISHOP: "Tượng",
    chess.ROOK: "Xe",
    chess.QUEEN: "Hậu",
    chess.KING: "Vua",
}

PROMO_SYMBOL_TO_TYPE = {
    "q": chess.QUEEN,
    "r": chess.ROOK,
    "b": chess.BISHOP,
    "n": chess.KNIGHT,
}


@dataclass
class SquareDiff:
    square: str
    before: str | None
    after: str | None

    def to_dict(self) -> dict[str, str | None]:
        return {"square": self.square, "before": self.before, "after": self.after}


@dataclass
class MoveAnalysisResult:
    valid: bool
    status_code: str  # "LEGAL", "ILLEGAL", "NO_CHANGE", "AMBIGUOUS_DIFF"
    move_uci: str | None = None
    move_san: str | None = None
    from_square: str | None = None
    to_square: str | None = None
    piece_moved: str | None = None
    captured_piece: str | None = None
    promotion: str | None = None
    move_type: str | None = None  # "normal", "capture", "castling", "en_passant", "promotion"
    reason_vi: str = ""
    game_event: str | None = None  # "check", "checkmate", "stalemate", "draw"
    changed_squares: list[SquareDiff] = field(default_factory=list)
    used_probabilistic_filter: bool = False
    filtered_noise_squares: list[str] = field(default_factory=list)
    report: ErrorReport = field(default_factory=ErrorReport)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "status_code": self.status_code,
            "move_uci": self.move_uci,
            "move_san": self.move_san,
            "from_square": self.from_square,
            "to_square": self.to_square,
            "piece_moved": self.piece_moved,
            "piece_moved_vi": FEN_TO_VI.get(self.piece_moved, "") if self.piece_moved else None,
            "captured_piece": self.captured_piece,
            "captured_piece_vi": FEN_TO_VI.get(self.captured_piece, "") if self.captured_piece else None,
            "promotion": self.promotion,
            "move_type": self.move_type,
            "reason_vi": self.reason_vi,
            "game_event": self.game_event,
            "changed_squares": [d.to_dict() for d in self.changed_squares],
            "used_probabilistic_filter": self.used_probabilistic_filter,
            "filtered_noise_squares": self.filtered_noise_squares,
            "report": self.report.to_dict(),
        }


@dataclass
class PositionValidationResult:
    valid_fide: bool
    fen: str
    invalid_squares: list[str] = field(default_factory=list)
    report: ErrorReport = field(default_factory=ErrorReport)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid_fide": self.valid_fide,
            "fen": self.fen,
            "invalid_squares": self.invalid_squares,
            "report": self.report.to_dict(),
        }


def validate_board_position(
    piece_map: dict[str, str],
    turn: str = "w",
    castling: str = "KQkq",
) -> PositionValidationResult:
    """Bộ kiểm tra tính hợp lệ của thế cờ & chuỗi FEN chuẩn FIDE (học từ ScanChess & Chessions):
    - Đúng 1 Vua Trắng & 1 Vua Đen; 2 Vua không được đứng cạnh nhau.
    - Không có Tốt nằm ở hàng 1 hoặc hàng 8.
    - Bên không đến lượt đi không thể đang ở trạng thái bị chiếu.
    - Kiểm tra tổng số quân (<=16 mỗi bên), số Tốt (<=8 mỗi bên) và hạn mức quân phong cấp.
    """
    report = ErrorReport()
    invalid_squares: set[str] = set()

    board = piece_map_to_board(piece_map, turn=turn, castling=castling)
    fen_str = board.fen()

    if len(piece_map) == 0:
        report.add_error(
            "E_FEN_EMPTY",
            "Bàn cờ trống",
            "Không có quân cờ nào trên bàn để tạo thế cờ hợp lệ.",
            suggestion="Tải ảnh rõ nét hơn hoặc đặt quân cờ lên bàn 2D.",
        )
        return PositionValidationResult(valid_fide=False, fen=fen_str, invalid_squares=[], report=report)

    counts: dict[str, int] = {}
    king_squares: dict[str, list[str]] = {"K": [], "k": []}
    for sq, ch in piece_map.items():
        counts[ch] = counts.get(ch, 0) + 1
        if ch in ("K", "k"):
            king_squares[ch].append(sq)
        if ch in ("P", "p") and sq[1] in ("1", "8"):
            invalid_squares.add(sq)
            report.add_error(
                "E_FEN_PAWN_EDGE_RANK",
                f"Tốt nằm sai hàng tại {sq}",
                f"{FEN_TO_VI[ch]} tại ô {sq} vi phạm luật FIDE (Tốt không bao giờ được đứng ở hàng 1 hoặc hàng 8).",
                square=sq,
                suggestion="Kiểm tra xem AI có nhận nhầm Tốt với quân khác hoặc chọn sai hướng bàn cờ.",
            )

    # 1. Đúng 1 Vua mỗi bên
    for k_ch, side_vi in (("K", "Trắng"), ("k", "Đen")):
        ks = king_squares[k_ch]
        if len(ks) == 0:
            report.add_error(
                "E_FEN_MISSING_KING",
                f"Thiếu Vua {side_vi}",
                f"Thế cờ không có quân Vua {side_vi} (mọi thế cờ FIDE hợp lệ phải có đúng 1 Vua mỗi bên).",
                suggestion="Kiểm tra xem Vua có bị nhận nhầm thành Hậu hoặc bị khuất không rồi sửa tay trên bàn 2D.",
            )
        elif len(ks) > 1:
            for s in ks:
                invalid_squares.add(s)
            report.add_error(
                "E_FEN_EXTRA_KING",
                f"Có {len(ks)} Vua {side_vi}",
                f"Phát hiện nhiều hơn 1 Vua {side_vi} tại các ô: {', '.join(sorted(ks))}.",
                square=sorted(ks)[0],
                suggestion="Thường do AI nhận nhầm Hậu thành Vua — bấm vào ô sai trên bàn cờ 2D để đổi lại.",
            )

    # 2. Hai Vua không được đứng cạnh nhau
    if len(king_squares["K"]) == 1 and len(king_squares["k"]) == 1:
        wk_sq = chess.parse_square(king_squares["K"][0])
        bk_sq = chess.parse_square(king_squares["k"][0])
        if chess.square_distance(wk_sq, bk_sq) <= 1:
            invalid_squares.add(king_squares["K"][0])
            invalid_squares.add(king_squares["k"][0])
            report.add_error(
                "E_FEN_ADJACENT_KINGS",
                "Hai Vua đứng sát nhau (bất hợp lệ)",
                f"Vua Trắng ({king_squares['K'][0]}) và Vua Đen ({king_squares['k'][0]}) không được đứng ở hai ô kề nhau.",
                square=king_squares["K"][0],
                suggestion="Kiểm tra lại vị trí 2 quân Vua trên bàn cờ 2D.",
            )

        # 3. Bên không đến lượt đi không thể đang bị chiếu
        opp_color = not board.turn
        opp_king_sq = wk_sq if opp_color == chess.WHITE else bk_sq
        if board.is_attacked_by(board.turn, opp_king_sq):
            opp_vi = "Trắng" if opp_color == chess.WHITE else "Đen"
            turn_vi = "Trắng" if board.turn == chess.WHITE else "Đen"
            opp_sq_name = chess.square_name(opp_king_sq)
            invalid_squares.add(opp_sq_name)
            report.add_error(
                "E_FEN_OPPONENT_IN_CHECK",
                f"Vua {opp_vi} đang bị chiếu dù đang là lượt bên {turn_vi}",
                f"Theo luật FIDE, khi đến lượt bên {turn_vi} đi thì Vua {opp_vi} (tại {opp_sq_name}) không thể đang bị chiếu.",
                square=opp_sq_name,
                suggestion="Kiểm tra xem bạn đã chọn đúng Lượt đi (Trắng/Đen) chưa hoặc có quân nào nhận nhầm ô.",
            )

    # 4. Kiểm tra số lượng quân & hạn mức phong cấp
    for is_white, side_vi in ((True, "Trắng"), (False, "Đen")):
        p_ch = "P" if is_white else "p"
        total = sum(v for k, v in counts.items() if k.isupper() == is_white)
        pawns = counts.get(p_ch, 0)
        if total > 16:
            report.add_error(
                "E_FEN_TOO_MANY_PIECES",
                f"Bên {side_vi} có quá 16 quân ({total} quân)",
                f"Phát hiện {total} quân {side_vi} (tối đa hợp lệ là 16).",
                suggestion="Kiểm tra các ô bị nhận trùng hoặc giảm nhiễu nền.",
            )
        if pawns > 8:
            report.add_error(
                "E_FEN_TOO_MANY_PAWNS",
                f"Bên {side_vi} có quá 8 Tốt ({pawns} Tốt)",
                f"Phát hiện {pawns} Tốt {side_vi} (mỗi bên chỉ có tối đa 8 Tốt).",
                suggestion="Sửa tay các quân bị nhận nhầm thành Tốt trên bàn cờ 2D.",
            )
        # Hạn mức phong cấp: tổng quân thừa (Q>1, R>2, B>2, N>2) không được vượt quá số Tốt đã mất (8 - pawns)
        base_caps = (("Q", 1), ("R", 2), ("B", 2), ("N", 2)) if is_white else (("q", 1), ("r", 2), ("b", 2), ("n", 2))
        extra_promoted = sum(max(0, counts.get(sym, 0) - cap) for sym, cap in base_caps)
        missing_pawns = max(0, 8 - pawns)
        if extra_promoted > missing_pawns:
            report.add_warning(
                "W_FEN_PROMOTION_BUDGET",
                f"Số quân mạnh bên {side_vi} vượt hạn mức phong cấp",
                f"Bên {side_vi} có {extra_promoted} quân vượt mức xuất phát nhưng chỉ thiếu {missing_pawns} Tốt.",
                suggestion="Có thể AI nhận nhầm loại quân (vd: Tượng/Hậu); hãy đối chiếu lại trên bàn 2D.",
            )

    return PositionValidationResult(
        valid_fide=not report.has_errors,
        fen=fen_str,
        invalid_squares=sorted(invalid_squares),
        report=report,
    )


def board_to_piece_map(board: chess.Board) -> dict[str, str]:
    """Chuyển chess.Board thành dict {'e2': 'P', ...}."""
    out: dict[str, str] = {}
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece is not None:
            out[chess.square_name(sq)] = piece.symbol()
    return out


def piece_map_to_board(
    piece_map: dict[str, str],
    turn: str = "w",
    castling: str = "KQkq",
    ep_square: str = "-",
) -> chess.Board:
    """Dựng chess.Board từ piece_map {'e2': 'P', ...}."""
    board = chess.Board.empty()
    for sq_name, sym in piece_map.items():
        sq = chess.parse_square(sq_name)
        board.set_piece_at(sq, chess.Piece.from_symbol(sym))
    board.turn = chess.WHITE if turn == "w" else chess.BLACK

    # Chỉ giữ quyền nhập thành thực sự khớp với vị trí Vua & Xe hiện tại
    valid_castling = ""
    if "K" in castling and board.piece_at(chess.E1) == chess.Piece(chess.KING, chess.WHITE) and board.piece_at(chess.H1) == chess.Piece(chess.ROOK, chess.WHITE):
        valid_castling += "K"
    if "Q" in castling and board.piece_at(chess.E1) == chess.Piece(chess.KING, chess.WHITE) and board.piece_at(chess.A1) == chess.Piece(chess.ROOK, chess.WHITE):
        valid_castling += "Q"
    if "k" in castling and board.piece_at(chess.E8) == chess.Piece(chess.KING, chess.BLACK) and board.piece_at(chess.H8) == chess.Piece(chess.ROOK, chess.BLACK):
        valid_castling += "k"
    if "q" in castling and board.piece_at(chess.E8) == chess.Piece(chess.KING, chess.BLACK) and board.piece_at(chess.A8) == chess.Piece(chess.ROOK, chess.BLACK):
        valid_castling += "q"
    board.set_castling_fen(valid_castling or "-")
    if ep_square and ep_square != "-":
        try:
            board.ep_square = chess.parse_square(ep_square)
        except ValueError:
            board.ep_square = None
    return board


def _find_blocking_square(board: chess.Board, from_sq: int, to_sq: int) -> str | None:
    """Tìm ô đầu tiên có quân cản đường giữa from_sq và to_sq (cho Xe, Tượng, Hậu)."""
    f1, r1 = chess.square_file(from_sq), chess.square_rank(from_sq)
    f2, r2 = chess.square_file(to_sq), chess.square_rank(to_sq)
    df, dr = f2 - f1, r2 - r1
    step_f = 0 if df == 0 else (1 if df > 0 else -1)
    step_r = 0 if dr == 0 else (1 if dr > 0 else -1)

    cf, cr = f1 + step_f, r1 + step_r
    while (cf, cr) != (f2, r2):
        sq = chess.square(cf, cr)
        if board.piece_at(sq) is not None:
            return chess.square_name(sq)
        cf += step_f
        cr += step_r
    return None


def explain_illegal_move(
    board: chess.Board,
    from_name: str,
    to_name: str,
    promotion_sym: str | None = None,
) -> tuple[str, str]:
    """Trả về (mã_lỗi, giải_thích_tiếng_Việt_chi_tiết) cho một nước đi không hợp lệ."""
    from_sq = chess.parse_square(from_name)
    to_sq = chess.parse_square(to_name)
    piece = board.piece_at(from_sq)

    if piece is None:
        return "E_EMPTY_ORIGIN", f"Ô xuất phát {from_name} không có quân cờ nào."

    turn_vi = "Trắng" if board.turn == chess.WHITE else "Đen"
    piece_vi = FEN_TO_VI[piece.symbol()]

    if piece.color != board.turn:
        return (
            "E_WRONG_TURN",
            f"Sai lượt đi: Hiện tại là lượt của bên {turn_vi}, không được di chuyển {piece_vi} ({from_name} → {to_name}).",
        )

    target = board.piece_at(to_sq)
    if target is not None and target.color == piece.color:
        return (
            "E_CAPTURE_OWN_PIECE",
            f"Không được ăn quân cùng màu: {piece_vi} tại {from_name} không thể di chuyển vào ô {to_name} đang có {FEN_TO_VI[target.symbol()]}.",
        )

    f1, r1 = chess.square_file(from_sq), chess.square_rank(from_sq)
    f2, r2 = chess.square_file(to_sq), chess.square_rank(to_sq)
    df, dr = f2 - f1, r2 - r1
    adf, adr = abs(df), abs(dr)

    # Kiểm tra hình học di chuyển riêng của từng quân
    pt = piece.piece_type
    if pt == chess.PAWN:
        direction = 1 if piece.color == chess.WHITE else -1
        start_rank = 1 if piece.color == chess.WHITE else 6
        promo_rank = 7 if piece.color == chess.WHITE else 0

        if dr * direction <= 0:
            return "E_PAWN_BACKWARD", f"{piece_vi} ({from_name} → {to_name}) không được đi lùi hoặc đi ngang."
        if df == 0:
            if target is not None:
                return "E_PAWN_BLOCKED", f"{piece_vi} đi thẳng không thể ăn quân tại ô {to_name} (Tốt chỉ ăn chéo 1 ô)."
            if adr == 2:
                if r1 != start_rank:
                    return "E_PAWN_TWO_STEPS", f"{piece_vi} chỉ được đi 2 ô ở nước xuất phát (hàng {'2' if direction == 1 else '7'}), không thể đi 2 ô từ {from_name}."
                mid_sq = chess.square(f1, r1 + direction)
                if board.piece_at(mid_sq) is not None:
                    return "E_PATH_BLOCKED", f"{piece_vi} ({from_name} → {to_name}) bị cản đường tại ô {chess.square_name(mid_sq)}."
            elif adr > 2:
                return "E_PAWN_DISTANCE", f"{piece_vi} không thể đi quá 2 ô ({from_name} → {to_name})."
        elif adf == 1 and dr == direction:
            if target is None and board.ep_square != to_sq:
                return "E_PAWN_DIAG_EMPTY", f"{piece_vi} chỉ được đi chéo ({from_name} → {to_name}) khi ăn quân đối phương (hoặc bắt tốt qua đường hợp lệ)."
        else:
            return "E_PAWN_PATTERN", f"{piece_vi} đi sai quy tắc ({from_name} → {to_name})."

        if r2 == promo_rank and not promotion_sym:
            return "E_PAWN_PROMOTION", f"{piece_vi} đi đến hàng cuối ({to_name}) bắt buộc phải phong cấp (Hậu/Xe/Tượng/Mã)."

    elif pt == chess.KNIGHT:
        if (adf, adr) not in ((1, 2), (2, 1)):
            return "E_KNIGHT_PATTERN", f"{piece_vi} ({from_name} → {to_name}) đi sai quy tắc: Mã bắt buộc phải đi theo hình chữ L (2×1)."

    elif pt == chess.BISHOP:
        if adf != adr or adf == 0:
            return "E_BISHOP_PATTERN", f"{piece_vi} ({from_name} → {to_name}) chỉ được đi theo đường chéo."
        blocker = _find_blocking_square(board, from_sq, to_sq)
        if blocker:
            return "E_PATH_BLOCKED", f"{piece_vi} ({from_name} → {to_name}) không thể nhảy qua quân đang cản tại ô {blocker}."

    elif pt == chess.ROOK:
        if df != 0 and dr != 0:
            return "E_ROOK_PATTERN", f"{piece_vi} ({from_name} → {to_name}) chỉ được đi thẳng theo hàng ngang hoặc cột dọc."
        blocker = _find_blocking_square(board, from_sq, to_sq)
        if blocker:
            return "E_PATH_BLOCKED", f"{piece_vi} ({from_name} → {to_name}) không thể nhảy qua quân đang cản tại ô {blocker}."

    elif pt == chess.QUEEN:
        if df != 0 and dr != 0 and adf != adr:
            return "E_QUEEN_PATTERN", f"{piece_vi} ({from_name} → {to_name}) chỉ được đi thẳng (ngang/dọc) hoặc chéo."
        blocker = _find_blocking_square(board, from_sq, to_sq)
        if blocker:
            return "E_PATH_BLOCKED", f"{piece_vi} ({from_name} → {to_name}) không thể nhảy qua quân đang cản tại ô {blocker}."

    elif pt == chess.KING:
        if adr == 0 and adf == 2:
            # Thử nhập thành nhưng không hợp lệ
            if board.is_check():
                return "E_CASTLING_IN_CHECK", f"Không thể nhập thành ({from_name} → {to_name}) khi Vua {turn_vi} đang bị chiếu."
            return (
                "E_CASTLING_ILLEGAL",
                f"Nhập thành không hợp lệ ({from_name} → {to_name}): Vua/Xe đã di chuyển trước đó, có quân cản đường, hoặc Vua đi qua ô bị đối phương kiểm soát.",
            )
        if max(adf, adr) > 1:
            return "E_KING_DISTANCE", f"{piece_vi} ({from_name} → {to_name}) chỉ được đi 1 ô theo mọi hướng."

    # Nếu hình học di chuyển đúng mà vẫn không có trong legal_moves => vi phạm bảo vệ Vua (bị chiếu / tự mở chiếu)
    promo_t = PROMO_SYMBOL_TO_TYPE.get(promotion_sym.lower()) if promotion_sym else None
    cand = chess.Move(from_sq, to_sq, promotion=promo_t)
    if board.is_pseudo_legal(cand) and not board.is_legal(cand):
        if board.is_check():
            return (
                "E_KING_IN_CHECK",
                f"Nước đi không hợp lệ ({from_name} → {to_name}): Vua {turn_vi} đang bị chiếu, bạn bắt buộc phải hóa giải nước chiếu!",
            )
        return (
            "E_SELF_CHECK",
            f"Nước đi không hợp lệ ({from_name} → {to_name}): Nước đi này khiến Vua {turn_vi} bị chiếu!",
        )

    return "E_MOVE_ILLEGAL", f"Nước đi {piece_vi} ({from_name} → {to_name}) không tuân theo luật cờ vua."


def _classify_game_event(board_after: chess.Board) -> tuple[str | None, str]:
    if board_after.is_checkmate():
        winner = "Đen" if board_after.turn == chess.WHITE else "Trắng"
        return "checkmate", f" CHIẾU HẾT! Bên {winner} chiến thắng."
    if board_after.is_stalemate():
        return "stalemate", " HÒA CỜ (Pat — đối phương hết nước đi hợp lệ nhưng không bị chiếu)."
    if board_after.is_insufficient_material():
        return "draw", " HÒA CỜ (không đủ lực lượng để chiếu hết)."
    if board_after.is_check():
        checked_side = "Trắng" if board_after.turn == chess.WHITE else "Đen"
        return "check", f" CHIẾU VUA {checked_side}!"
    return None, ""


def validate_explicit_move(
    board: chess.Board,
    from_name: str,
    to_name: str,
    promotion_sym: str | None = None,
    changed_squares: list[SquareDiff] | None = None,
) -> MoveAnalysisResult:
    """Kiểm tra tính hợp lệ của một nước đi cụ thể (from -> to) trên bàn cờ `board`."""
    report = ErrorReport()
    diffs = changed_squares or []

    try:
        from_sq = chess.parse_square(from_name)
        to_sq = chess.parse_square(to_name)
    except ValueError:
        report.add_error("E_BAD_SQUARE", "Tọa độ ô không hợp lệ", f"Ô {from_name} hoặc {to_name} không tồn tại.")
        return MoveAnalysisResult(valid=False, status_code="ILLEGAL", reason_vi="Tọa độ ô không hợp lệ.", changed_squares=diffs, report=report)

    piece = board.piece_at(from_sq)
    target = board.piece_at(to_sq)

    promo_t = PROMO_SYMBOL_TO_TYPE.get(promotion_sym.lower()) if promotion_sym else None
    # Tự động gán phong Hậu nếu người dùng test nước đi tay tới hàng 1/8 mà chưa chọn
    if promo_t is None and piece is not None and piece.piece_type == chess.PAWN:
        r2 = chess.square_rank(to_sq)
        if (piece.color == chess.WHITE and r2 == 7) or (piece.color == chess.BLACK and r2 == 0):
            # Chỉ tự gợi ý khi kiểm tra explicit không đi kèm promotion từ ảnh
            if not diffs:
                promo_t = chess.QUEEN
                promotion_sym = "q"

    cand = chess.Move(from_sq, to_sq, promotion=promo_t)

    if cand in board.legal_moves:
        san = board.san(cand)
        if board.is_castling(cand):
            mtype = "castling"
        elif board.is_en_passant(cand):
            mtype = "en_passant"
        elif cand.promotion is not None:
            mtype = "promotion"
        elif board.is_capture(cand):
            mtype = "capture"
        else:
            mtype = "normal"

        captured_sym: str | None = None
        if board.is_en_passant(cand):
            captured_sym = "p" if board.turn == chess.WHITE else "P"
        elif target is not None:
            captured_sym = target.symbol()

        board_copy = board.copy()
        board_copy.push(cand)
        event, event_text = _classify_game_event(board_copy)

        piece_sym = piece.symbol() if piece else None
        p_vi = FEN_TO_VI.get(piece_sym or "", "Quân cờ")
        extra = ""
        if mtype == "castling":
            extra = " (Nhập thành)"
        elif mtype == "en_passant":
            extra = " (Bắt tốt qua đường)"
        elif mtype == "promotion" and promotion_sym:
            promo_fen = promotion_sym.upper() if board.turn == chess.WHITE else promotion_sym.lower()
            extra = f" (Phong cấp thành {FEN_TO_VI[promo_fen]})"
        elif captured_sym:
            extra = f" (Ăn {FEN_TO_VI[captured_sym]})"

        reason = f"Nước đi hợp lệ: {p_vi} {from_name} → {to_name} [{san}]{extra}.{event_text}"
        return MoveAnalysisResult(
            valid=True,
            status_code="LEGAL",
            move_uci=cand.uci(),
            move_san=san,
            from_square=from_name,
            to_square=to_name,
            piece_moved=piece_sym,
            captured_piece=captured_sym,
            promotion=promotion_sym,
            move_type=mtype,
            reason_vi=reason,
            game_event=event,
            changed_squares=diffs,
            report=report,
        )

    code, reason_vi = explain_illegal_move(board, from_name, to_name, promotion_sym)
    report.add_error(
        code,
        "Cảnh báo nước đi không hợp lệ",
        reason_vi,
        square=to_name,
        suggestion="Hãy hoàn tác nước đi sai luật này trên bàn cờ thật và thực hiện nước đi hợp lệ khác.",
    )
    return MoveAnalysisResult(
        valid=False,
        status_code="ILLEGAL",
        from_square=from_name,
        to_square=to_name,
        piece_moved=piece.symbol() if piece else None,
        captured_piece=target.symbol() if target else None,
        promotion=promotion_sym,
        reason_vi=reason_vi,
        changed_squares=diffs,
        report=report,
    )


def _freeze_stationary_squares(
    prev_map: dict[str, str],
    new_piece_map: dict[str, str],
    pixel_diff_scores: dict[str, float] | None,
) -> tuple[dict[str, str], list[str]]:
    """Dùng bản đồ sai khác điểm ảnh LAB (đã đăng ký ORB+RANSAC) để ĐÓNG BĂNG các ô đứng yên:
    Nếu một ô có điểm absdiff thấp rõ rệt so với ô thay đổi mạnh nhất -> không hề có quân di chuyển
    tại ô đó => giữ nguyên trạng thái từ Ảnh 1 để triệt tiêu nhiễu nhấp nháy nhãn YOLO!
    """
    if not pixel_diff_scores:
        return dict(new_piece_map), []

    vals = list(pixel_diff_scores.values())
    if not vals:
        return dict(new_piece_map), []

    vals_sorted = sorted(vals)
    med = vals_sorted[len(vals_sorted) // 2]
    mads = sorted(abs(v - med) for v in vals)
    mad = mads[len(mads) // 2]
    max_px = max(vals)

    # Chỉ áp dụng đóng băng khi thực sự có tín hiệu thay đổi vật lý nổi bật so với nền đứng yên
    if max_px < max(22.0, med + 15.0):
        return dict(new_piece_map), []

    # Ngưỡng tách ô đứng yên vs ô thay đổi vật lý
    stationary_cut = min(0.46 * max_px, max(16.0, med + max(10.0, 2.8 * mad)))

    frozen_map = dict(new_piece_map)
    frozen_squares: list[str] = []
    all_sqs = sorted(set(prev_map.keys()) | set(new_piece_map.keys()))
    for sq in all_sqs:
        if prev_map.get(sq) == new_piece_map.get(sq):
            continue
        px = pixel_diff_scores.get(sq, max_px)
        if px < stationary_cut:
            if sq in prev_map:
                frozen_map[sq] = prev_map[sq]
            else:
                frozen_map.pop(sq, None)
            frozen_squares.append(sq)
    return frozen_map, frozen_squares


def _try_probabilistic_legal_match(
    prev_board: chess.Board,
    prev_map: dict[str, str],
    new_piece_map: dict[str, str],
    diffs: list[SquareDiff],
    square_confidences: dict[str, float] | None,
    pixel_diff_scores: dict[str, float] | None,
) -> tuple[chess.Move, list[str], chess.Board | None] | None:
    """Suy luận nước đi theo xác suất kết hợp Bản đồ sai khác điểm ảnh (cv2.absdiff — Ch. 2 CT 2.19)
    và tập nước đi hợp lệ FIDE (học từ LiveChess2FEN):
    1. Chỉ cứu trường hợp nước đi THẬT khớp với một legal move nhưng có ô ĐỨNG YÊN bị YOLO
       nhấp nháy (có điểm absdiff thấp hoặc độ tự tin YOLO thấp).
    2. Hỗ trợ khôi phục loại quân cùng màu nếu Ảnh 1 nhận nhầm loại quân ở ô đi nhưng Ảnh 2
       nhận rõ quân hợp lệ tại ô đích (vd: Ảnh 1 thấy K ở e2, Ảnh 2 thấy P ở e4 -> hợp lệ e2->e4!).
    Tuyệt đối KHÔNG ghi đè một nước đi 2-ô sai luật rõ ràng.
    """
    if len(diffs) == 2:
        emptied = [d for d in diffs if d.before is not None and d.after is None]
        arrived = [d for d in diffs if d.after is not None]
        if len(emptied) == 1 and len(arrived) == 1 and emptied[0].before == arrived[0].after:
            return None

    has_pixel = bool(pixel_diff_scores)
    has_conf = bool(square_confidences)
    if not has_pixel and not has_conf:
        return None

    max_px = max(pixel_diff_scores.values()) if pixel_diff_scores else 0.0
    px_high_thresh = max(18.0, 0.42 * max_px) if has_pixel else 0.0
    px_low_thresh = max(14.0, 0.34 * max_px) if has_pixel else 0.0

    scored_candidates: list[tuple[float, chess.Move, list[str]]] = []
    for move in prev_board.legal_moves:
        test_b = prev_board.copy()
        test_b.push(move)
        exp_map = board_to_piece_map(test_b)

        move_squares = {
            sq for sq in (set(prev_map.keys()) | set(exp_map.keys()))
            if prev_map.get(sq) != exp_map.get(sq)
        }
        mismatches = [
            sq for sq in (set(exp_map.keys()) | set(new_piece_map.keys()))
            if exp_map.get(sq) != new_piece_map.get(sq)
        ]
        if not mismatches:
            return move, [], None

        move_mismatches = [sq for sq in mismatches if sq in move_squares]
        noise_squares = [sq for sq in mismatches if sq not in move_squares]

        max_allowed_noise = 6 if has_pixel else 2
        if len(noise_squares) > max_allowed_noise:
            continue
        if len(move_mismatches) > 1:
            continue

        if len(move_mismatches) == 1:
            msq = move_mismatches[0]
            if not has_pixel or (pixel_diff_scores or {}).get(msq, 0.0) < px_high_thresh:
                continue
            exp_ch = exp_map.get(msq)
            obs_ch = new_piece_map.get(msq)
            if not (exp_ch and obs_ch and (exp_ch.isupper() == obs_ch.isupper())):
                continue

        move_evidence_ok = True
        score = 12.0 - 2.5 * len(move_mismatches) - 1.2 * len(noise_squares)
        for msq in move_squares:
            if has_pixel:
                px_val = (pixel_diff_scores or {}).get(msq, 0.0)
                if px_val >= px_high_thresh:
                    score += 2.2
                elif msq not in move_mismatches and px_val >= px_low_thresh:
                    score += 0.6
                else:
                    move_evidence_ok = False
                    break
        if not move_evidence_ok:
            continue

        noise_explained = True
        for nsq in noise_squares:
            px_low = has_pixel and ((pixel_diff_scores or {}).get(nsq, 999.0) < px_low_thresh)
            conf_low = has_conf and ((square_confidences or {}).get(nsq, 1.0) < 0.65)
            prev_ch = prev_map.get(nsq)
            obs_ch = new_piece_map.get(nsq)
            same_color_swap = bool(prev_ch and obs_ch and (prev_ch.isupper() == obs_ch.isupper()))
            if px_low:
                score += 1.5
            elif conf_low or (same_color_swap and len(move_mismatches) == 0):
                score += 0.6
            else:
                noise_explained = False
                break

        if not noise_explained:
            continue

        scored_candidates.append((score, move, sorted(noise_squares + move_mismatches)))

    if scored_candidates:
        scored_candidates.sort(key=lambda item: item[0], reverse=True)
        best_score, best_move, filtered = scored_candidates[0]
        if len(scored_candidates) < 2 or (best_score - scored_candidates[1][0]) >= 0.8:
            return best_move, filtered, None

    # Trường hợp bổ sung: Ảnh 1 nhận nhầm loại quân cùng màu ở ô xuất phát (vd: e2 thấy K nhưng Ảnh 2 thấy P ở e4)
    if has_pixel:
        emptied = [d for d in diffs if d.before is not None and d.after is None and (pixel_diff_scores or {}).get(d.square, 0.0) >= px_high_thresh]
        arrived = [d for d in diffs if d.after is not None and d.before != d.after and (pixel_diff_scores or {}).get(d.square, 0.0) >= px_high_thresh]
        emptied.sort(key=lambda d: (pixel_diff_scores or {}).get(d.square, 0.0), reverse=True)
        arrived.sort(key=lambda d: (pixel_diff_scores or {}).get(d.square, 0.0), reverse=True)
        for fd in emptied[:3]:
            for td in arrived[:3]:
                assert fd.before is not None and td.after is not None
                if fd.before.isupper() != td.after.isupper():
                    continue
                is_white = td.after.isupper()
                if (is_white and prev_board.turn != chess.WHITE) or ((not is_white) and prev_board.turn != chess.BLACK):
                    continue
                fixed_b = prev_board.copy()
                f_sq = chess.parse_square(fd.square)
                t_sq = chess.parse_square(td.square)
                fixed_b.set_piece_at(f_sq, chess.Piece.from_symbol(td.after))
                cand = chess.Move(f_sq, t_sq)
                if cand in fixed_b.legal_moves:
                    other_noise = [d.square for d in diffs if d.square not in (fd.square, td.square)]
                    return cand, sorted(other_noise + [fd.square]), fixed_b

    return None


def infer_and_validate_move(
    prev_board: chess.Board,
    new_piece_map: dict[str, str],
    square_confidences: dict[str, float] | None = None,
    pixel_diff_scores: dict[str, float] | None = None,
) -> MoveAnalysisResult:
    """So sánh trạng thái bàn cờ hiện tại (prev_board) với ma trận mới nhận diện được
    (new_piece_map) để suy luận nước đi và kiểm tra tính hợp lệ theo luật cờ vua.
    Hỗ trợ đóng băng ô đứng yên bằng phép trừ ảnh cv2.absdiff (đã đăng ký ORB+RANSAC) + lọc nhiễu LiveChess2FEN.
    """
    prev_map = board_to_piece_map(prev_board)
    report = ErrorReport()

    raw_squares = sorted(set(prev_map.keys()) | set(new_piece_map.keys()))
    raw_diffs = [
        SquareDiff(sq, prev_map.get(sq), new_piece_map.get(sq))
        for sq in raw_squares
        if prev_map.get(sq) != new_piece_map.get(sq)
    ]

    # Trường hợp 0: Không thay đổi
    if len(raw_diffs) == 0:
        msg = "Không phát hiện thay đổi nào trên bàn cờ so với trạng thái trước đó."
        report.add_warning(
            "E_MOVE_NO_CHANGE",
            "Chưa có nước đi mới",
            msg,
            suggestion="Kiểm tra xem bạn có upload nhầm lại ảnh cũ hay chưa di chuyển quân cờ không.",
        )
        return MoveAnalysisResult(
            valid=False,
            status_code="NO_CHANGE",
            reason_vi=msg,
            changed_squares=raw_diffs,
            report=report,
        )

    # Ưu tiên 0: Nếu bản đồ thô đã khớp 100% một nước đi hợp lệ FIDE (2-4 ô: đi thường, nhập thành, en passant, phong cấp) -> chốt ngay!
    if len(raw_diffs) <= 4:
        for move in prev_board.legal_moves:
            test_b = prev_board.copy()
            test_b.push(move)
            if board_to_piece_map(test_b) == new_piece_map:
                promo_sym = chess.piece_symbol(move.promotion) if move.promotion else None
                return validate_explicit_move(
                    prev_board,
                    chess.square_name(move.from_square),
                    chess.square_name(move.to_square),
                    promotion_sym=promo_sym,
                    changed_squares=raw_diffs,
                )

    # Nếu chưa khớp trực tiếp (và có > 2 ô thay đổi nghi nhiễu): Đóng băng các ô đứng yên có điểm absdiff thấp!
    if len(raw_diffs) > 2:
        effective_after, frozen_sqs = _freeze_stationary_squares(prev_map, new_piece_map, pixel_diff_scores)
    else:
        effective_after, frozen_sqs = dict(new_piece_map), []

    all_squares = sorted(set(prev_map.keys()) | set(effective_after.keys()))
    diffs = [
        SquareDiff(sq, prev_map.get(sq), effective_after.get(sq))
        for sq in all_squares
        if prev_map.get(sq) != effective_after.get(sq)
    ]

    # Ưu tiên 1 (sau khi đã đóng băng ô đứng yên): Kiểm tra khớp chính xác với nước đi hợp lệ
    if 1 <= len(diffs) <= 4 and frozen_sqs:
        for move in prev_board.legal_moves:
            test_b = prev_board.copy()
            test_b.push(move)
            if board_to_piece_map(test_b) == effective_after:
                promo_sym = chess.piece_symbol(move.promotion) if move.promotion else None
                res = validate_explicit_move(
                    prev_board,
                    chess.square_name(move.from_square),
                    chess.square_name(move.to_square),
                    promotion_sym=promo_sym,
                    changed_squares=diffs,
                )
                res.used_probabilistic_filter = True
                res.filtered_noise_squares = frozen_sqs
                res.report.add_info(
                    "I_STATIONARY_NOISE_FILTERED",
                    f"Đã lọc {len(frozen_sqs)} ô đứng yên bị nhiễu nhận diện (ORB + absdiff)",
                    f"Phép đăng ký ảnh và trừ ảnh LAB xác nhận các ô ({', '.join(frozen_sqs[:6])}) không hề di chuyển vật lý.",
                )
                return res

    # Ưu tiên 2 (học từ LiveChess2FEN): Suy luận nước đi theo xác suất kết hợp cv2.absdiff + luật cờ
    if len(diffs) <= 12:
        prob_match = _try_probabilistic_legal_match(
            prev_board, prev_map, effective_after, diffs, square_confidences, pixel_diff_scores
        )
        if prob_match is not None:
            best_move, filtered_sqs, fixed_board = prob_match
            use_board = fixed_board if fixed_board is not None else prev_board
            promo_sym = chess.piece_symbol(best_move.promotion) if best_move.promotion else None
            res = validate_explicit_move(
                use_board,
                chess.square_name(best_move.from_square),
                chess.square_name(best_move.to_square),
                promotion_sym=promo_sym,
                changed_squares=diffs,
            )
            all_filtered = sorted(set(frozen_sqs) | set(filtered_sqs))
            res.used_probabilistic_filter = True
            res.filtered_noise_squares = all_filtered
            res.report.add_info(
                "I_PROBABILISTIC_MOVE_MATCH",
                "Đã tự động lọc nhiễu nhận diện trên ô đứng yên (ORB + absdiff + Luật cờ)",
                f"Phép đăng ký ảnh và trừ ảnh (Ch. 2 CT 2.19) kết hợp bộ luật FIDE xác nhận nước đi thực sự là {res.move_san} ({res.from_square} → {res.to_square}).",
            )
            return res

    # Nếu không khớp nước đi hợp lệ nào -> lọc theo các ô thay đổi vật lý rõ nhất để chẩn đoán ĐÚNG nước đi sai luật!
    diag_diffs = diffs
    if pixel_diff_scores and len(diffs) > 2:
        max_px = max(pixel_diff_scores.values()) if pixel_diff_scores else 0.0
        px_cut = max(18.0, 0.45 * max_px)
        phys_diffs = [d for d in diffs if pixel_diff_scores.get(d.square, 0.0) >= px_cut]
        if len(phys_diffs) in (2, 4):
            diag_diffs = phys_diffs

    if len(diag_diffs) > 4:
        sq_list = ", ".join(d.square for d in diag_diffs[:8]) + ("..." if len(diag_diffs) > 8 else "")
        msg = (
            f"Phát hiện {len(diag_diffs)} ô bị thay đổi cùng lúc ({sq_list}) — vượt quá tối đa 4 ô của một nước đi hợp lệ. "
            "Có thể bạn đã đi nhiều nước cùng lúc, góc chụp 2 ảnh quá khác nhau hoặc cần chỉnh lại 4 góc bàn cờ."
        )
        report.add_error(
            "E_MOVE_TOO_MANY_CHANGES",
            "Thay đổi bàn cờ bất thường (> 4 ô)",
            msg,
            suggestion="Thử bấm '✏️ Chỉnh 4 góc Ảnh 1 / Ảnh 2' để căn khít 2 bàn cờ rồi kiểm tra lại.",
            details={"changed_count": len(diag_diffs), "squares": [d.square for d in diag_diffs]},
        )
        return MoveAnalysisResult(
            valid=False,
            status_code="AMBIGUOUS_DIFF",
            reason_vi=msg,
            changed_squares=diag_diffs,
            report=report,
        )

    emptied = [d for d in diag_diffs if d.before is not None and d.after is None]
    occupied_or_changed = [d for d in diag_diffs if d.after is not None]

    # Trường hợp 4 ô đổi: thử kiểm tra ý định nhập thành sai luật
    if len(diag_diffs) == 4 and len(emptied) == 2 and len(occupied_or_changed) == 2:
        king_from = next((d for d in emptied if d.before in ("K", "k")), None)
        king_to = next((d for d in occupied_or_changed if d.after in ("K", "k")), None)
        if king_from and king_to and king_from.before == king_to.after:
            return validate_explicit_move(
                prev_board, king_from.square, king_to.square, changed_squares=diag_diffs
            )

    # Trường hợp 2 ô đổi: 1 ô trống đi, 1 ô có quân mới đến
    if len(diag_diffs) == 2 and len(emptied) == 1 and len(occupied_or_changed) == 1:
        f_diff = emptied[0]
        t_diff = occupied_or_changed[0]
        assert f_diff.before is not None and t_diff.after is not None

        if f_diff.before == t_diff.after:
            return validate_explicit_move(
                prev_board, f_diff.square, t_diff.square, changed_squares=diag_diffs
            )

        same_color = f_diff.before.isupper() == t_diff.after.isupper()
        if f_diff.before.lower() == "p" and same_color and t_diff.after.lower() in PROMO_SYMBOL_TO_TYPE:
            return validate_explicit_move(
                prev_board,
                f_diff.square,
                t_diff.square,
                promotion_sym=t_diff.after.lower(),
                changed_squares=diag_diffs,
            )

        msg = (
            f"Biến đổi quân cờ bất hợp lệ: {FEN_TO_VI[f_diff.before]} rời ô {f_diff.square} "
            f"nhưng ô {t_diff.square} lại xuất hiện {FEN_TO_VI[t_diff.after]}."
        )
        report.add_error(
            "E_PIECE_MUTATION",
            "Loại quân thay đổi bất thường",
            msg,
            square=t_diff.square,
            suggestion="Kiểm tra xem AI có nhận nhầm tên quân tại ô đích hoặc 4 góc bàn cờ bị lệch không.",
        )
        return MoveAnalysisResult(
            valid=False,
            status_code="ILLEGAL",
            from_square=f_diff.square,
            to_square=t_diff.square,
            piece_moved=f_diff.before,
            reason_vi=msg,
            changed_squares=diag_diffs,
            report=report,
        )

    desc_parts = []
    for d in diag_diffs:
        b_txt = FEN_TO_VI[d.before] if d.before else "Trống"
        a_txt = FEN_TO_VI[d.after] if d.after else "Trống"
        desc_parts.append(f"ô {d.square}: {b_txt} → {a_txt}")
    detail_txt = "; ".join(desc_parts)
    msg = (
        f"Thay đổi không tạo thành nước đi hợp lệ ({len(diag_diffs)} ô thay đổi: {detail_txt}). "
        "Có thể là nước đi sai luật (vd: nhấc bỏ quân khỏi bàn, thêm quân lạ) hoặc AI nhận sót 1 ô."
    )
    report.add_error(
        "E_MOVE_ILLEGAL_DIFF",
        "Trạng thái bàn cờ thay đổi không hợp lệ",
        msg,
        square=diag_diffs[0].square,
        suggestion="Đối chiếu 2 ảnh lưới 8×8 bên dưới; nếu góc bàn cờ lệch hãy dùng nút Chỉnh 4 góc.",
    )
    return MoveAnalysisResult(
        valid=False,
        status_code="ILLEGAL",
        reason_vi=msg,
        changed_squares=diag_diffs,
        report=report,
    )


def infer_and_validate_move_between_maps(
    before_map: dict[str, str],
    after_map: dict[str, str],
    turn: str = "auto",
    square_confidences: dict[str, float] | None = None,
    pixel_diff_scores: dict[str, float] | None = None,
) -> MoveAnalysisResult:
    """Phân tích nước đi giữa 2 piece_map với hỗ trợ `turn='auto'` (tự nhận diện bên Trắng/Đen đi)."""
    if turn in ("w", "b"):
        prev_board = piece_map_to_board(before_map, turn=turn)
        return infer_and_validate_move(
            prev_board, after_map, square_confidences=square_confidences, pixel_diff_scores=pixel_diff_scores
        )

    # Tự suy luận bên nào vừa đi: thử cả 2 lượt (ưu tiên bên có quân rời ô với absdiff cao nhất)
    res_w = infer_and_validate_move(
        piece_map_to_board(before_map, turn="w"),
        after_map,
        square_confidences=square_confidences,
        pixel_diff_scores=pixel_diff_scores,
    )
    if res_w.valid:
        return res_w

    res_b = infer_and_validate_move(
        piece_map_to_board(before_map, turn="b"),
        after_map,
        square_confidences=square_confidences,
        pixel_diff_scores=pixel_diff_scores,
    )
    if res_b.valid:
        return res_b

    # Nếu cả 2 đều không hợp lệ -> tránh báo giả "E_WRONG_TURN" khi người dùng đang để Tự động!
    w_wrong_turn = any(e.code == "E_WRONG_TURN" for e in res_w.report.errors)
    b_wrong_turn = any(e.code == "E_WRONG_TURN" for e in res_b.report.errors)
    if w_wrong_turn and not b_wrong_turn:
        return res_b
    return res_w
