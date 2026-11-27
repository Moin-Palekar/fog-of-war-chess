"""Tests for the JEPA agent: agents/jepa/model.py, the training pieces in jepa/train.py, and
agents/jepa/agent.py playing real positions."""
import copy
import importlib.util
import json
import os
import shutil
import sys

import numpy as np
import torch
from safetensors.torch import save_file

from fow.game import Game

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AGENT_DIR = os.path.join(ROOT, "agents", "jepa")
CONFIG = {"in_planes": 22, "channels": 64, "blocks": 4, "latent_channels": 8}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


model = load("jepa_model_under_test", os.path.join(AGENT_DIR, "model.py"))
train = load("jepa_train_under_test", os.path.join(ROOT, "jepa", "train.py"))


def test_scores_one_per_move():
    net = model.JepaNet(**CONFIG)
    scores = net(torch.rand(2, 22, 8, 8), torch.randint(0, 4096, (2, 5)))
    assert scores.shape == (2, 5)


def test_under_one_million_parameters():
    net = model.JepaNet(**CONFIG)
    assert sum(v.numel() for v in net.state_dict().values()) < 1_000_000


def test_prediction_depends_on_the_move():
    torch.manual_seed(0)
    net = model.JepaNet(**CONFIG).eval()
    z = net.encoder(torch.rand(1, 22, 8, 8))
    pred = net.predict(z, torch.tensor([[12 * 64 + 28, 6 * 64 + 21]]))   # e2e4 and g1f3
    assert not torch.allclose(pred[0, 0], pred[0, 1])


def test_legal_lists_recover_the_moves_and_mark_padding():
    masks = np.zeros((2, 4096), np.uint8)
    masks[0, [5, 300, 4095]] = 1
    masks[1, 7] = 1
    moves, valid = train.legal_lists(np.packbits(masks, axis=1))
    assert moves[0].tolist() == [5, 300, 4095]
    assert moves[1, 0].item() == 7
    assert valid.tolist() == [[True, True, True], [True, False, False]]
    assert train.teacher_positions(moves, valid, torch.tensor([300, 7])).tolist() == [1, 0]


def test_one_training_step_gives_finite_losses_and_moves_the_target():
    torch.manual_seed(0)
    net = model.JepaNet(**CONFIG)
    target_encoder = copy.deepcopy(net.encoder)
    masks = np.zeros((2, 4096), np.uint8)
    masks[:, [10, 20, 30, 40]] = 1
    moves, valid = train.legal_lists(np.packbits(masks, axis=1))
    target = train.teacher_positions(moves, valid, torch.tensor([20, 40]))
    cand = torch.tensor([[20, 10, 30, 40], [40, 10, 20, 30]])
    next_planes = torch.rand(2 * 4, 22, 8, 8).round()
    z = net.encoder(torch.rand(2, 22, 8, 8).round())
    loss_move, _ = train.move_loss(net, z, moves, valid, target)
    loss_jepa = train.jepa_loss(net, target_encoder, z, cand, next_planes)
    (loss_move + loss_jepa).backward()
    torch.optim.SGD(net.parameters(), lr=0.1).step()
    before = [p.clone() for p in target_encoder.parameters()]
    train.ema_update(target_encoder, net.encoder, 0.5)
    assert torch.isfinite(loss_move) and torch.isfinite(loss_jepa)
    assert any(not torch.equal(b, p) for b, p in zip(before, target_encoder.parameters()))


def make_agent_dir(path):
    for name in ("agent.py", "features.py", "model.py"):
        shutil.copy(os.path.join(AGENT_DIR, name), path / name)
    json.dump(CONFIG, open(path / "config.json", "w"))
    (path / "weights").mkdir()
    torch.manual_seed(0)
    save_file(model.JepaNet(**CONFIG).state_dict(), str(path / "weights" / "model.safetensors"))


def new_agent(path):
    for name in ("features", "model"):
        sys.modules.pop(name, None)       # load this folder's own helpers, as the host does
    agent = load("jepa_agent_under_test", str(path / "agent.py")).Agent(str(path), "cpu")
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