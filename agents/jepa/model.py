"""JEPA agent networks.

Encoder    fogged planes [B, 22, 8, 8] -> latent [B, D]        (D = latent_channels * 64)
Predictor  latent [B, M, D] + moves [B, M] -> predicted latent after each move [B, M, D]
JepaNet    encoder + predictor + scoring head: forward(x, moves) -> one score per move [B, M]

During training (jepa/train.py) a target encoder, an exponential moving average of the encoder,
encodes the full real board after a move, and the predictor learns to match it. That target
encoder is not part of this file's saved weights; the agent never uses it.
"""
import torch
import torch.nn as nn


class Block(nn.Module):
    """The baseline's residual block: two 3x3 convolutions with a skip connection."""

    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        return torch.relu(x + self.b2(self.c2(y)))


class Encoder(nn.Module):
    """Planes [B, in_planes, 8, 8] -> latent [B, latent_channels * 64]."""

    def __init__(self, in_planes=22, channels=64, blocks=4, latent_channels=8):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_planes, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels), nn.ReLU())
        self.blocks = nn.Sequential(*[Block(channels) for _ in range(blocks)])
        self.out = nn.Conv2d(channels, latent_channels, 1)

    def forward(self, x):
        return self.out(self.blocks(self.stem(x))).flatten(1)


class Predictor(nn.Module):
    """(latent [..., D], move indices [...]) -> predicted latent after the move [..., D].

    A move index is from_square * 64 + to_square, in the board orientation of features.py.
    The prediction is the current latent plus a learned change."""

    def __init__(self, latent_dim=512, move_dim=64, hidden=256):
        super().__init__()
        self.from_emb = nn.Embedding(64, move_dim)
        self.to_emb = nn.Embedding(64, move_dim)
        self.mlp = nn.Sequential(nn.Linear(latent_dim + 2 * move_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, latent_dim))

    def forward(self, z, moves):
        m = torch.cat([self.from_emb(moves // 64), self.to_emb(moves % 64)], dim=-1)
        return z + self.mlp(torch.cat([z, m], dim=-1))


class JepaNet(nn.Module):
    """Everything the agent needs at play time: encoder, predictor and scoring head."""

    def __init__(self, in_planes=22, channels=64, blocks=4, latent_channels=8, move_dim=64, hidden=256):
        super().__init__()
        latent_dim = latent_channels * 64
        self.encoder = Encoder(in_planes, channels, blocks, latent_channels)
        self.predictor = Predictor(latent_dim, move_dim, hidden)
        self.head = nn.Sequential(nn.Linear(latent_dim, 64), nn.ReLU(), nn.Linear(64, 1))

    def predict(self, z, moves):
        """z [B, D], moves [B, M] -> predicted latents [B, M, D]."""
        return self.predictor(z.unsqueeze(1).expand(-1, moves.shape[1], -1), moves)

    def score(self, pred):
        """Predicted latents [..., D] -> scores [...]."""
        return self.head(pred).squeeze(-1)

    def forward(self, x, moves):
        """Planes [B, in_planes, 8, 8] and moves [B, M] -> one score per move [B, M]."""
        return self.score(self.predict(self.encoder(x), moves))