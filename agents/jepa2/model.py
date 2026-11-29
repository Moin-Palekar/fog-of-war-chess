"""JEPA v2: uncover the hidden board as a latent map (one 16-number vector per square),
then uncover the board after each legal move and score each result."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def norm(ch):
    return nn.GroupNorm(8, ch)


class Block(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.n1 = norm(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.n2 = norm(ch)

    def forward(self, x):
        h = F.relu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        return F.relu(x + h)


class Tower(nn.Module):
    """3x3 stem, residual blocks, 1x1 output. Keeps the 8x8 board shape."""

    def __init__(self, in_ch, ch, blocks, out_ch):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, ch, 3, padding=1, bias=False), norm(ch), nn.ReLU()
        )
        self.blocks = nn.Sequential(*[Block(ch) for _ in range(blocks)])
        self.out = nn.Conv2d(ch, out_ch, 1)

    def forward(self, x):
        return self.out(self.blocks(self.stem(x)))


def move_planes(moves):
    """moves [B, M] with index from*64+to -> [B*M, 2, 8, 8] one-hot from/to planes."""
    flat = moves.reshape(-1)
    n = flat.shape[0]
    planes = torch.zeros(n, 2, 64, device=moves.device)
    rows = torch.arange(n, device=moves.device)
    planes[rows, 0, flat // 64] = 1.0
    planes[rows, 1, flat % 64] = 1.0
    return planes.view(n, 2, 8, 8)


class JepaNet2(nn.Module):
    def __init__(self, in_planes=22, channels=64, blocks=4, latent_channels=16):
        super().__init__()
        d = latent_channels
        self.encoder = Tower(in_planes, channels, blocks, d)
        self.uncover_now = Tower(d, 32, 2, d)
        self.uncover_after = Tower(d + 2, 16, 2, d)
        self.score_head = nn.Sequential(
            nn.Conv2d(d, 8, 1), nn.ReLU(), nn.Flatten(),
            nn.Linear(8 * 64, 64), nn.ReLU(), nn.Linear(64, 1),
        )
        self.piece_head = nn.Conv2d(d, 13, 1)  # 0 empty, 1..12 pieces (pieces arm only)

    def board(self, x):
        """Fogged planes [B, 22, 8, 8] -> uncovered board map [B, D, 8, 8]."""
        x = x.view(x.shape[0], -1, 8, 8)
        z = self.encoder(x)
        return z + self.uncover_now(z)

    def after(self, board, moves):
        """Board map [B, D, 8, 8] and moves [B, M] -> board after each move [B, M, D, 8, 8]."""
        b, m = moves.shape
        shape = board.shape[1:]
        rep = board.unsqueeze(1).expand(b, m, *shape).reshape(b * m, *shape)
        out = rep + self.uncover_after(torch.cat([rep, move_planes(moves)], 1))
        return out.view(b, m, *shape)

    def score(self, after):
        """[B, M, D, 8, 8] -> scores [B, M]."""
        b, m = after.shape[:2]
        return self.score_head(after.reshape(b * m, *after.shape[2:])).view(b, m)

    def forward(self, x, moves):
        return self.score(self.after(self.board(x), moves))
