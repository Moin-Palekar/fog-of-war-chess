"""Tests for the planning labels in jepa/generate_data.py (plan_labels and --plan-nodes)."""
import importlib.util
import os
import shutil

import chess
import chess.engine
import numpy as np
import pytest

from fow.bots import stockfish_path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("jepa_gen_plan_under_test", os.path.join(ROOT, "jepa", "generate_data.py"))
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def have_stockfish():
    try:
        path = stockfish_path()
    except Exception:
        return False
    return bool(path) and (os.path.exists(path) or shutil.which(path) is not None)


needs_stockfish = pytest.mark.skipif(not have_stockfish(), reason="Stockfish not available")


def test_cp_to_value_curve():
    assert gen.cp_to_value(0) == 0.5
    assert abs(gen.cp_to_value(400) - 10 / 11) < 1e-9
    assert abs(gen.cp_to_value(-400) - 1 / 11) < 1e-9
    assert gen.cp_to_value(gen.MATE_CP) > 0.99


def test_their_king_already_captured_is_a_win():
    after = chess.Board("8/8/8/8/8/8/8/4K3 b - - 0 1")          # no black king
    value, cp, reply, ok = gen.plan_labels(None, after, chess.WHITE, 10)
    assert value == 1.0 and cp == gen.KING_CP and ok
    assert reply.board_fen() == after.board_fen()


def test_my_king_capturable_is_a_loss_and_the_reply_captures_it():
    after = chess.Board("4r2k/8/8/8/8/8/8/4K3 b - - 0 1")       # black rook can take the white king
    value, cp, reply, ok = gen.plan_labels(None, after, chess.WHITE, 10)
    assert value == 0.0 and cp == -gen.KING_CP and ok
    assert reply.king(chess.WHITE) is None
    assert reply.piece_at(chess.E1) == chess.Piece(chess.ROOK, chess.BLACK)


def test_pawn_capturing_the_king_on_the_last_rank_promotes():
    after = chess.Board("7k/8/8/8/8/8/1p6/K7 b - - 0 1")        # black pawn b2 takes the king on a1
    value, cp, reply, ok = gen.plan_labels(None, after, chess.WHITE, 10)
    assert value == 0.0 and ok
    assert reply.piece_at(chess.A1) == chess.Piece(chess.QUEEN, chess.BLACK)


@needs_stockfish
def test_stockfish_value_and_reply_after_e4():
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path())
    try:
        after = gen.board_after(chess.Board(), "e2e4")
        value, cp, reply, ok = gen.plan_labels(engine, after, chess.WHITE, 2000)
    finally:
        engine.quit()
    assert ok and 0.2 < value < 0.8 and abs(cp) < 200
    assert value == gen.cp_to_value(cp)
    assert reply.turn == chess.WHITE and len(reply.piece_map()) == 32
    assert reply.board_fen() != after.board_fen()


@needs_stockfish
def test_worker_with_planning_labels_keeps_the_teacher_labels(tmp_path):
    plain, plan = tmp_path / "plain", tmp_path / "plan"
    plain.mkdir()
    plan.mkdir()
    gen.worker((0, 2, 200, 0.5, str(plain), 0))
    gen.worker((0, 2, 200, 0.5, str(plan), 0, 200))
    a = np.load(plain / "shard_0_0.npz")
    b = np.load(plan / "shard_0_0.npz")
    for key in ("x", "y", "legal", "full_x", "cand", "next_x"):
        assert np.array_equal(a[key], b[key]), key
    assert "value" not in a and "cp" not in a
    n = len(b["y"])
    assert b["value"].shape == (n, gen.K) and b["cp"].shape == (n, gen.K)
    assert b["value_ok"].shape == (n, gen.K) and b["reply_x"].shape == (n, gen.K, 176)
    assert b["value_ok"].dtype == bool and b["value_ok"].mean() > 0.9
    ok = b["value"][b["value_ok"]]
    assert ok.min() >= 0.0 and ok.max() <= 1.0
    assert np.abs(b["cp"]).max() <= gen.KING_CP


@needs_stockfish
def test_worker_with_an_agent_playing_keeps_its_positions(tmp_path):
    import json
    import torch
    from safetensors.torch import save_file
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    for name in ("agent.py", "features.py", "model.py"):
        shutil.copy(os.path.join(ROOT, "agents", "plan", name), agent_dir / name)
    cfg = {"in_planes": 22, "channels": 64, "blocks": 4, "latent_channels": 16,
           "plan_steps": 1, "value_weight": 5.0, "aux": "jepa", "cp_scale": 1000.0}
    json.dump(cfg, open(agent_dir / "config.json", "w"))
    (agent_dir / "weights").mkdir()
    spec = importlib.util.spec_from_file_location("plan_model_for_gen_test", agent_dir / "model.py")
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    torch.manual_seed(0)
    net = model.PlanNet(22, 64, 4, 16, 1, 5.0)
    save_file(net.state_dict(), str(agent_dir / "weights" / "model.safetensors"))
    out = tmp_path / "out"
    out.mkdir()
    n = gen.worker((0, 2, 200, 1.0, str(out), 3, 200, str(agent_dir), "bot:greedy"))
    d = np.load(out / "shard_3_0.npz")
    assert n > 0 and len(d["y"]) == n
    assert d["value"].shape == (n, gen.K) and d["reply_x"].shape == (n, gen.K, 176)
    assert d["value_ok"].mean() > 0.9


def _random_plan_agent(path):
    import json
    import torch
    from safetensors.torch import save_file
    path.mkdir()
    for name in ("agent.py", "features.py", "model.py"):
        shutil.copy(os.path.join(ROOT, "agents", "plan", name), path / name)
    json.dump({"in_planes": 22, "channels": 64, "blocks": 4, "latent_channels": 16, "plan_steps": 1,
               "value_weight": 5.0, "aux": "jepa", "cp_scale": 1000.0}, open(path / "config.json", "w"))
    (path / "weights").mkdir()
    spec = importlib.util.spec_from_file_location("plan_model_for_gen_test2", path / "model.py")
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    torch.manual_seed(0)
    save_file(model.PlanNet(22, 64, 4, 16, 1, 5.0).state_dict(), str(path / "weights" / "model.safetensors"))


@needs_stockfish
def test_single_opponent_output_unchanged_by_the_new_options(tmp_path):
    _random_plan_agent(tmp_path / "agent")
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    gen.worker((0, 2, 200, 1.0, str(a), 3, 200, str(tmp_path / "agent"), "bot:greedy"))
    gen.worker((0, 2, 200, 1.0, str(b), 3, 200, str(tmp_path / "agent"), "bot:greedy", 0))
    da, db = np.load(a / "shard_3_0.npz"), np.load(b / "shard_3_0.npz")
    for key in ("x", "y", "legal", "cand", "value"):
        assert np.array_equal(da[key], db[key]), key


@needs_stockfish
def test_self_play_with_random_openings_keeps_both_sides(tmp_path):
    _random_plan_agent(tmp_path / "agent")
    out = tmp_path / "out"
    out.mkdir()
    n = gen.worker((0, 2, 200, 1.0, str(out), 4, 200, str(tmp_path / "agent"), "self,bot:greedy", 4))
    d = np.load(out / "shard_4_0.npz")
    assert n > 0 and len(d["y"]) == n and d["value"].shape == (n, gen.K)
