"""Unit test đầy đủ cho bộ luật cờ vua (6 loại quân + luật đặc biệt), kiểm định FEN
và suy luận nước đi kết hợp bản đồ sai khác ảnh cv2.absdiff.
"""

import chess

from src.chess_rules import (
    board_to_piece_map,
    infer_and_validate_move,
    piece_map_to_board,
    validate_board_position,
    validate_explicit_move,
)


def test_legal_basic_moves_all_pieces():
    board = chess.Board()
    for uci_from, uci_to, expected_san in [
        ("e2", "e4", "e4"),      # Tốt trắng đi 2 ô
        ("e7", "e5", "e5"),      # Tốt đen đi 2 ô
        ("g1", "f3", "Nf3"),     # Mã trắng
        ("b8", "c6", "Nc6"),     # Mã đen
        ("f1", "c4", "Bc4"),     # Tượng trắng
        ("f8", "c5", "Bc5"),     # Tượng đen
        ("e1", "g1", "O-O"),     # Nhập thành gần (Vua + Xe)
    ]:
        res = validate_explicit_move(board, uci_from, uci_to)
        assert res.valid, f"Expected legal {uci_from}->{uci_to}, got {res.reason_vi}"
        assert res.move_san == expected_san
        board.push(chess.Move.from_uci(res.move_uci))


def test_illegal_moves_specific_reasons():
    b = chess.Board()
    res = validate_explicit_move(b, "e7", "e5")
    assert not res.valid and res.report.errors[0].code == "E_WRONG_TURN"

    res = validate_explicit_move(b, "a1", "a2")
    assert not res.valid and res.report.errors[0].code == "E_CAPTURE_OWN_PIECE"

    res = validate_explicit_move(b, "e2", "d3")
    assert not res.valid and res.report.errors[0].code == "E_PAWN_DIAG_EMPTY"

    res = validate_explicit_move(b, "a1", "a4")
    assert not res.valid and res.report.errors[0].code == "E_PATH_BLOCKED"

    res = validate_explicit_move(b, "g1", "g3")
    assert not res.valid and res.report.errors[0].code == "E_KNIGHT_PATTERN"

    b_back = piece_map_to_board({"e4": "P", "e1": "K", "e8": "k"}, turn="w")
    res = validate_explicit_move(b_back, "e4", "e3")
    assert not res.valid and res.report.errors[0].code == "E_PAWN_BACKWARD"

    b_rook = piece_map_to_board({"d4": "R", "e1": "K", "e8": "k"}, turn="w")
    res = validate_explicit_move(b_rook, "d4", "f6")
    assert not res.valid and res.report.errors[0].code == "E_ROOK_PATTERN"

    b_bishop = piece_map_to_board({"d4": "B", "e1": "K", "e8": "k"}, turn="w")
    res = validate_explicit_move(b_bishop, "d4", "d7")
    assert not res.valid and res.report.errors[0].code == "E_BISHOP_PATTERN"


def test_king_in_check_and_self_check():
    b = piece_map_to_board({"e1": "K", "a2": "P", "e8": "r", "h8": "k"}, turn="w")
    assert b.is_check()
    res = validate_explicit_move(b, "a2", "a3")
    assert not res.valid and res.report.errors[0].code == "E_KING_IN_CHECK"

    b_pin = piece_map_to_board({"e1": "K", "e2": "R", "e8": "r", "h8": "k"}, turn="w")
    res_pin = validate_explicit_move(b_pin, "e2", "d2")
    assert not res_pin.valid and res_pin.report.errors[0].code == "E_SELF_CHECK"


def test_special_moves_inference_from_piece_maps():
    # 1. Nhập thành (4 ô thay đổi)
    b = chess.Board("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1")
    after_castle = board_to_piece_map(b)
    del after_castle["e1"]
    del after_castle["h1"]
    after_castle["g1"] = "K"
    after_castle["f1"] = "R"
    res = infer_and_validate_move(b, after_castle)
    assert res.valid and res.move_type == "castling" and res.move_san == "O-O"

    # 2. Bắt tốt qua đường (3 ô thay đổi)
    b_ep = chess.Board("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3")
    after_ep = board_to_piece_map(b_ep)
    del after_ep["e5"]
    del after_ep["d5"]
    after_ep["d6"] = "P"
    res_ep = infer_and_validate_move(b_ep, after_ep)
    assert res_ep.valid and res_ep.move_type == "en_passant" and res_ep.move_uci == "e5d6"

    # 3. Phong cấp (Tốt e7 -> Hậu e8)
    b_promo = chess.Board("7k/4P3/8/8/8/8/8/4K3 w - - 0 1")
    after_promo = board_to_piece_map(b_promo)
    del after_promo["e7"]
    after_promo["e8"] = "Q"
    res_promo = infer_and_validate_move(b_promo, after_promo)
    assert res_promo.valid and res_promo.move_type == "promotion" and res_promo.promotion == "q"


def test_diff_edge_cases_no_change_and_too_many_changes():
    b = chess.Board()
    pm = board_to_piece_map(b)

    res_same = infer_and_validate_move(b, pm)
    assert not res_same.valid and res_same.status_code == "NO_CHANGE"

    pm_corrupt = {k: v for k, v in pm.items() if k not in {"a2", "b2", "c2", "d2", "e2", "f2"}}
    res_many = infer_and_validate_move(b, pm_corrupt)
    assert not res_many.valid and res_many.status_code == "AMBIGUOUS_DIFF"


def test_strict_fide_position_validator():
    v_ok = validate_board_position(board_to_piece_map(chess.Board()), turn="w")
    assert v_ok.valid_fide is True
    assert len(v_ok.invalid_squares) == 0

    v_no_k = validate_board_position({"e1": "K", "e2": "P"}, turn="w")
    assert v_no_k.valid_fide is False
    assert any(e.code == "E_FEN_MISSING_KING" for e in v_no_k.report.errors)

    v_adj = validate_board_position({"e4": "K", "e5": "k"}, turn="w")
    assert v_adj.valid_fide is False
    assert any(e.code == "E_FEN_ADJACENT_KINGS" for e in v_adj.report.errors)

    v_bad = validate_board_position({"e1": "K", "e8": "k", "e2": "R", "a8": "P"}, turn="w")
    assert v_bad.valid_fide is False
    codes = {e.code for e in v_bad.report.errors}
    assert "E_FEN_PAWN_EDGE_RANK" in codes
    assert "E_FEN_OPPONENT_IN_CHECK" in codes


def test_probabilistic_legal_move_matching_with_absdiff():
    b = chess.Board()
    noisy_after = board_to_piece_map(b)
    del noisy_after["e2"]
    noisy_after["e4"] = "P"
    noisy_after["d8"] = "k"  # Nhiễu YOLO trên ô đứng yên

    px_diff = {chess.square_name(sq): 2.0 for sq in chess.SQUARES}
    px_diff["e2"] = 68.0
    px_diff["e4"] = 72.0
    px_diff["d8"] = 3.5

    res = infer_and_validate_move(b, noisy_after, pixel_diff_scores=px_diff)
    assert res.valid is True
    assert res.move_san == "e4"
    assert res.used_probabilistic_filter is True
    assert "d8" in res.filtered_noise_squares

    # Nước đi sai luật thật sự (Tốt nhảy 3 ô a2 -> a5) tuyệt đối không được cứu thành hợp lệ
    bad_after = board_to_piece_map(b)
    del bad_after["a2"]
    bad_after["a5"] = "P"
    px_bad = {chess.square_name(sq): 2.0 for sq in chess.SQUARES}
    px_bad["a2"] = 65.0
    px_bad["a5"] = 69.0
    res_bad = infer_and_validate_move(b, bad_after, pixel_diff_scores=px_bad)
    assert res_bad.valid is False
    assert res_bad.status_code == "ILLEGAL"
