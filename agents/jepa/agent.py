"""JEPA agent: encodes what it can see (features.py) plus a memory of enemy pieces, predicts the
latent after each legal move with the predictor, scores each predicted latent, and plays the
highest-scoring move. No search.
"""
import json
import os
import sys

import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import encode, legal_indices  # noqa: E402
from model import JepaNet  # noqa: E402
from fow.memory import Memory  # noqa: E402


class Agent:
    def __init__(self, agent_dir: str, device: str):
        cfg = json.load(open(os.path.join(agent_dir, "config.json")))
        self.device = torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(1)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        self.net = JepaNet(**cfg)
        self.net.load_state_dict(load_file(os.path.join(agent_dir, "weights", "model.safetensors")))
        self.net.to(self.device).eval()

    def reset(self, color: str, seed: int) -> None:
        self.memory = Memory()

    @torch.no_grad()
    def act(self, obs: dict) -> str:
        self.memory.update(obs)
        x = torch.from_numpy(encode(obs, self.memory.last_seen)).float().unsqueeze(0).to(self.device)
        legal = legal_indices(obs)                      # move index -> UCI string
        indices = list(legal)
        moves = torch.tensor(indices, dtype=torch.long, device=self.device).unsqueeze(0)
        scores = self.net(x, moves)[0].cpu()
        return legal[indices[int(scores.argmax())]]