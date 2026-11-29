"""Tests for the planning agent: agents/plan/model.py, the pieces of jepa/train_plan.py, and
agents/plan/agent.py playing real positions."""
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
AGENT_DIR = os.path.join(ROOT, "agents", "plan")
SIZE = {"in_planes": 22, "channels": 64, "blocks": 4, "latent_channels": 16}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


model = load("plan_model_under_test", os.path.join(AGENT_DIR, "model.py"))
trainp = load("plan_train_under_test", os.path.join(ROOT, "jepa", "train_plan.py"))


@pytest.mark.parametrize("steps", [1, 2])
def test_scores_one_per_move_and_under_one_million(steps):
    net = model.PlanNet(**SIZE, plan_steps=steps)
    assert net(torch.rand(2, 22, 8, 8), torch.randint(0, 4096, (2, 5))).shape == (2, 5)
    assert sum(v.numel() for v in net.state_dict().values()) < 1_000_000


def test_reply_predictor_only_in_two_steps_and_it_changes_the_board():
    assert model.PlanNet(**SIZE, plan_steps=1).reply is None
    torch.manual_seed(0)
    net = model.PlanNet(**SIZE, plan_steps=2).eval()
    after = net.after(net.board(torch.rand(1, 22, 8, 8)), torch.tensor([[12 * 64 + 28, 6 * 64 + 21]]))
    judged = net.judged(after)
    assert judged.shape == after.shape and not torch.allclose(judged, after)


def test_move_score_is_policy_plus_weighted_value():
    torch.manual_seed(0)
    net = model.PlanNet(**SIZE, plan_steps=2, value_weight=5.0).eval()
    x, moves = torch.rand(1, 22, 8, 8), torch.tensor([[796, 1300, 400]])
    with torch.no_grad():
        after = net.after(net.board(x), moves)
        policy, value = net.policy(after), torch.sigmoid(net.value_logit(net.judged(after)))
        assert torch.allclose(net(x, moves), F.log_softmax(policy, 1) + 5.0 * value, atol=1e-5)
        net.value_weight = 0.0
        assert torch.allclose(net(x, moves), F.log_softmax(policy, 1), atol=1e-5)


def test_cp_to_value_matches_the_generator_curve():
    assert trainp.cp_to_value(0.0, 1000.0) == 0.5
    assert abs(trainp.cp_to_value(1000.0, 1000.0) - 10 / 11) < 1e-9
    assert trainp.cp_to_value(9000.0, 1000.0) > 0.999


@pytest.mark.parametrize("steps", [1, 2])
def test_one_training_step_trains_policy_value_and_reply(steps):
    torch.manual_seed(0)
    net = model.PlanNet(**SIZE, plan_steps=steps)
    target_encoder = copy.deepcopy(net.encoder)
    masks = np.zeros((2, 4096), np.uint8)
    masks[:, [10, 20, 30, 40]] = 1
    moves, valid = trainp.legal_lists(np.packbits(masks, axis=1))
    target = trainp.teacher_positions(moves, valid, torch.tensor([20, 40]))
    cand = torch.tensor([[20, 10, 30, 40], [40, 10, 20, 30]])
    x = torch.rand(2, 22, 8, 8).round()
    x[:, :6] = 0
    x[:, 12] = 0
    x[:, 12, 0] = 1
    vt = torch.rand(2, 4)
    vok = torch.ones(2, 4, dtype=torch.bool)

    board = net.board(x)
    loss_move = F.cross_entropy(net.policy(net.after(board, moves)).masked_fill(~valid, -1e9), target)
    after_c = net.after(board, cand)
    judged_c = net.judged(after_c)
    loss_value = trainp.masked_mean(F.binary_cross_entropy_with_logits(net.value_logit(judged_c), vt, reduction="none"), vok)
    hidden = trainp.hidden_squares(x)
    loss_aux = trainp.uncover_loss(net, target_encoder, "jepa", judged_c.flatten(0, 1),
                                   torch.rand(8, 22, 8, 8).round(), hidden.repeat_interleave(4, 0))
    (loss_move + loss_value + loss_aux).backward()
    assert all(torch.isfinite(v) for v in (loss_move, loss_value, loss_aux))
    assert net.score_head[-1].weight.grad.abs().sum() > 0
    assert net.value_head[-1].weight.grad.abs().sum() > 0
    if steps == 2:
        assert net.reply.out.weight.grad.abs().sum() > 0


def make_agent_dir(path):
    for name in ("agent.py", "features.py", "model.py"):
        shutil.copy(os.path.join(AGENT_DIR, name), path / name)
    cfg = {**SIZE, "plan_steps": 2, "value_weight": 5.0, "aux": "jepa", "cp_scale": 1000.0}
    json.dump(cfg, open(path / "config.json", "w"))
    (path / "weights").mkdir()
    torch.manual_seed(0)
    save_file(model.PlanNet(**SIZE, plan_steps=2).state_dict(), str(path / "weights" / "model.safetensors"))


def new_agent(path):
    for name in ("features", "model"):
        sys.modules.pop(name, None)       # load this folder's own helpers, as the host does
    agent = load("plan_agent_under_test", str(path / "agent.py")).Agent(str(path), "cpu")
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
