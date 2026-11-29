"""Planning model: JEPA v2 (uncover the whole board, then the board after each legal move) plus
a reply predictor (the board after the opponent's reply) and a value head (how good that board is
for me, 0..1). The move is chosen by policy log-probability + value_weight * value.
plan_steps=1 judges the board right after my move (no reply predictor)."""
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


def map_head(d):
    return nn.Sequential(
        nn.Conv2d(d, 8, 1), nn.ReLU(), nn.Flatten(),
        nn.Linear(8 * 64, 64), nn.ReLU(), nn.Linear(64, 1),
    )


class PlanNet(nn.Module):
    def __init__(self, in_planes=22, channels=64, blocks=4, latent_channels=16,
                 plan_steps=2, value_weight=5.0):
        super().__init__()
        d = latent_channels
        self.plan_steps = plan_steps
        self.value_weight = value_weight
        self.encoder = Tower(in_planes, channels, blocks, d)
        self.uncover_now = Tower(d, 32, 2, d)
        self.uncover_after = Tower(d + 2, 16, 2, d)
        self.score_head = map_head(d)                     # policy: is this a likely good move?
        self.value_head = map_head(d)                     # value logit: how good for me?
        self.reply = Tower(d, 16, 2, d) if plan_steps == 2 else None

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

    def after_reply(self, after):
        """[B, M, D, 8, 8] board after my move -> board after the opponent's reply, same shape."""
        flat = after.reshape(-1, *after.shape[2:])
        return (flat + self.reply(flat)).view_as(after)

    def judged(self, after):
        """The board the value head judges: after the reply (plan_steps=2) or after my move (1)."""
        return self.after_reply(after) if self.plan_steps == 2 else after

    @staticmethod
    def per_move(head, maps):
        b, m = maps.shape[:2]
        return head(maps.reshape(b * m, *maps.shape[2:])).view(b, m)

    def policy(self, after):
        return self.per_move(self.score_head, after)

    def value_logit(self, judged):
        return self.per_move(self.value_head, judged)

    def combine(self, policy, value_logit):
        return F.log_softmax(policy, dim=1) + self.value_weight * torch.sigmoid(value_logit)

    def forward(self, x, moves):
        after = self.after(self.board(x), moves)
        return self.combine(self.policy(after), self.value_logit(self.judged(after)))
