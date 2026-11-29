"""Tests for JEPA v2: agents/jepa2/model.py, the training pieces in jepa/train2.py, and
agents/jepa2/agent.py playing real positions."""
import copy
import importlib.util
import json
import os
import shutil
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from fow.game import Game

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AGENT_DIR = os.path.join(ROOT, "agents", "jepa2")
CONFIG = {"in_planes": 22, "channels": 64, "blocks": 4, "latent_channels": 16}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


model = load("jepa2_model_under_test", os.path.join(AGENT_DIR, "model.py"))
train2 = load("jepa2_train_under_test", os.path.join(ROOT, "jepa", "train2.py"))


def test_scores_one_per_move():
    net = model.JepaNet2(**CONFIG)
    scores = net(torch.rand(2, 22, 8, 8), torch.randint(0, 4096, (2, 5)))
    assert scores.shape == (2, 5)


def test_under_one_million_parameters():
    net = model.JepaNet2(**CONFIG)
    assert sum(v.numel() for v in net.state_dict().values()) < 1_000_000


def test_board_after_depends_on_the_move():
    torch.manual_seed(0)
    net = model.JepaNet2(**CONFIG).eval()
    board = net.board(torch.rand(1, 22, 8, 8))
    after = net.after(board, torch.tensor([[12 * 64 + 28, 6 * 64 + 21]]))   # e2e4 and g1f3
    assert after.shape == (1, 2, 16, 8, 8)
    assert not torch.allclose(after[0, 0], after[0, 1])


def test_hidden_squares_exclude_visible_squares_and_own_pieces():
    x = torch.zeros(1, 22, 64)
    x[0, 0, 0] = 1          # own pawn on square 0
    x[0, 12, 1] = 1         # square 1 visible
    hidden = train2.hidden_squares(x.view(1, 22, 8, 8)).view(64)
    assert not hidden[0] and not hidden[1]
    assert hidden[2:].all()


def test_piece_labels():
    planes = torch.zeros(1, 22, 64)
    planes[0, 0, 0] = 1     # own pawn -> 1
    planes[0, 11, 63] = 1   # enemy king -> 12
    planes[0, 12] = 1       # visibility plane must not change the labels
    labels = train2.piece_labels(planes.view(1, 22, 8, 8)).view(64)
    assert labels[0] == 1 and labels[63] == 12
    assert (labels[1:63] == 0).all()


def test_norm_map_normalizes_each_square():
    m = train2.norm_map(torch.rand(2, 16, 8, 8) * 5 + 3)
    assert torch.allclose(m.mean(1), torch.zeros(2, 8, 8), atol=1e-5)
    assert torch.allclose(m.var(1, unbiased=False), torch.ones(2, 8, 8), atol=1e-3)


def test_masked_mean_uses_only_masked_values():
    values = torch.tensor([1.0, 2.0, 100.0])
    assert train2.masked_mean(values, torch.tensor([True, True, False])).item() == 1.5
    assert train2.masked_mean(values, torch.zeros(3, dtype=torch.bool)).item() == 0.0


@pytest.mark.parametrize("aux", ["jepa", "pieces"])
def test_one_training_step_trains_the_uncovering(aux):
    torch.manual_seed(0)
    net = model.JepaNet2(**CONFIG)
    target_encoder = copy.deepcopy(net.encoder)
    masks = np.zeros((2, 4096), np.uint8)
    masks[:, [10, 20, 30, 40]] = 1
    moves, valid = train2.legal_lists(np.packbits(masks, axis=1))
    target = train2.teacher_positions(moves, valid, torch.tensor([20, 40]))
    cand = torch.tensor([[20, 10, 30, 40], [40, 10, 20, 30]])
    x = torch.rand(2, 22, 8, 8).round()
    x[:, :6] = 0
    x[:, 12] = 0
    x[:, 12, 0] = 1                       # first rank visible, everything else hidden
    full = torch.rand(2, 22, 8, 8).round()
    nxt = torch.rand(2 * 4, 22, 8, 8).round()

    board = net.board(x)
    scores = net.score(net.after(board, moves)).masked_fill(~valid, -1e9)
    loss_move = F.cross_entropy(scores, target)
    hidden = train2.hidden_squares(x)
    assert hidden.sum() == 2 * 56
    after_c = net.after(board, cand).flatten(0, 1)
    loss_aux = (train2.uncover_loss(net, target_encoder, aux, board, full, hidden)
                + train2.uncover_loss(net, target_encoder, aux, after_c, nxt, hidden.repeat_interleave(4, 0)))
    (loss_move + loss_aux).backward()
    assert torch.isfinite(loss_move) and torch.isfinite(loss_aux)
    assert net.uncover_now.out.weight.grad.abs().sum() > 0
    assert net.uncover_after.out.weight.grad.abs().sum() > 0
    if aux == "pieces":
        assert net.piece_head.weight.grad.abs().sum() > 0
    torch.optim.SGD(net.parameters(), lr=0.1).step()
    if aux == "jepa":
        before = [p.clone() for p in target_encoder.parameters()]
        train2.ema_update(target_encoder, net.encoder, 0.5)
        assert any(not torch.equal(b, p) for b, p in zip(before, target_encoder.parameters()))


def make_agent_dir(path):
    for name in ("agent.py", "features.py", "model.py"):
        shutil.copy(os.path.join(AGENT_DIR, name), path / name)
    json.dump({**CONFIG, "aux": "jepa"}, open(path / "config.json", "w"))   # training adds "aux"
    (path / "weights").mkdir()
    torch.manual_seed(0)
    save_file(model.JepaNet2(**CONFIG).state_dict(), str(path / "weights" / "model.safetensors"))


def new_agent(path):
    for name in ("features", "model"):
        sys.modules.pop(name, None)       # load this folder's own helpers, as the host does
    agent = load("jepa2_agent_under_test", str(path / "agent.py")).Agent(str(path), "cpu")
    agent.reset("white", 0)
    return agent


def play(agent, plies=40):
    """The agent plays White; Black always plays its first legal move. Returns the agent's moves."""
    game, moves = Game(), []
    for _ in range(plies):
        if game.over:
            break
        obs = game.observation()
        if obs["color"] == "white":
            move = agent.act(obs)
            assert move in obs["legal_moves"]
            moves.append(move)
        else:
            move = obs["legal_moves"][0]
        game.play(move)
    return moves


def test_agent_plays_legal_moves_and_replays_them_exactly(tmp_path):
    make_agent_dir(tmp_path)
    first = play(new_agent(tmp_path))
    second = play(new_agent(tmp_path))
    assert len(first) > 0 and first == second
