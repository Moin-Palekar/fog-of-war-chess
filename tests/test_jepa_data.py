"""Tests for jepa/generate_data.py: the full-board encoding, the board copy after a move, the
candidate moves, and (when Stockfish is available) that the generator keeps exactly the course
generator's positions and labels."""
import importlib.util
import os
import random

import chess
import numpy as np
import pytest

from fow.game import Game

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("jepa_generate_data",
                                               os.path.join(ROOT, "jepa", "generate_data.py"))
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def has_stockfish():
    try:
        gen.stockfish_path()
        return True
    except RuntimeError:
        return False


def test_full_board_from_white_at_the_start():
    x = gen.encode_full(chess.Board(), "white")
    assert x.shape == (gen.N_PLANES, 8, 8)
    assert x[0].sum() == 8 and x[6].sum() == 8          # own and enemy pawns
    assert x[12].sum() == 64                            # every square visible
    assert x[13:19].sum() == 0                          # no memory planes
    assert x[19].all() and x[20].all()                  # both castling rights


def test_full_board_from_black_is_flipped():
    x = gen.encode_full(chess.Board(), "black")
    assert x[0, 1].sum() == 8                           # Black's own pawns on the second row
    assert x[6, 6].sum() == 8                           # White's pawns on the seventh row


def test_full_board_agrees_with_the_fogged_encoding_on_own_pieces():
    game = Game()
    for color in ("white", "black"):
        obs = game.observation()
        fogged = gen.encode(obs, {})
        full = gen.encode_full(game.board, color)
        assert (fogged[0:6] == full[0:6]).all()         # own pieces are always fully known
        assert (fogged[19:21] == full[19:21]).all()     # and so are own castling rights
        game.play("e2e4" if color == "white" else "e7e5")


def test_board_after_leaves_the_real_board_unchanged():
    board = chess.Board()
    after = gen.board_after(board, "e2e4")
    assert after.piece_at(chess.E4) is not None and after.piece_at(chess.E2) is None
    assert board.piece_at(chess.E2) is not None and board.piece_at(chess.E4) is None


def test_candidates_start_with_the_teacher_and_are_distinct():
    idx_to_uci = {i: f"move{i}" for i in range(30)}
    cand = gen.candidates(7, idx_to_uci, random.Random(0))
    assert len(cand) == gen.K and cand[0] == 7 and len(set(cand)) == gen.K


def test_candidates_repeat_the_teacher_when_few_moves_are_legal():
    cand = gen.candidates(3, {3: "a", 5: "b"}, random.Random(0))
    assert cand[0] == 3 and sorted(cand) == [3, 3, 3, 5]


@pytest.mark.skipif(not has_stockfish(), reason="needs Stockfish")
def test_generator_keeps_the_course_positions_and_labels(tmp_path):
    ours, course = tmp_path / "ours", tmp_path / "course"
    ours.mkdir()
    course.mkdir()
    gen.worker((0, 2, 200, 0.5, str(ours), 0))          # 2 games, 200 nodes per label
    gen._base.worker((0, 2, 200, 0.5, str(course), 0))
    a = np.load(ours / "shard_0_0.npz")
    b = np.load(course / "shard_0_0.npz")
    for key in ("x", "y", "legal"):
        assert np.array_equal(a[key], b[key])
    n = len(a["y"])
    assert a["cand"].shape == (n, gen.K)
    assert a["next_x"].shape == (n, gen.K, 176)
    assert np.array_equal(a["cand"][:, 0], a["y"])
    planes = np.unpackbits(a["next_x"], axis=2).reshape(n, gen.K, gen.N_PLANES, 64)
    assert (planes[:, :, 12] == 1).all()                # every target is a full board
    assert a["full_x"].shape == (n, 176)
    full = np.unpackbits(a["full_x"], axis=1).reshape(n, gen.N_PLANES, 8, 8)
    assert (full[:, 0:6] == a["x"][:, 0:6]).all()       # own pieces agree with the fogged view
    assert (a["x"][:, 6:12] <= full[:, 6:12]).all()     # every visible enemy piece is on the full board
    assert (full[:, 12] == 1).all()                     # the full board sees every square