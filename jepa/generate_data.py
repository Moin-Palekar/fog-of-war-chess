"""Generate data for the JEPA agents.

It plays and labels exactly the same games and positions as baselines/imitation/generate_data.py
(same --games, --workers and --seed give the same x, y and legal), and adds the FULL real board,
both now and after K candidate moves. Those full boards are used as training targets only; the
agent never sees them at play time.

    python jepa/generate_data.py --games 16000 --workers 8 --out data/jepa16k --seed 0
    python jepa/generate_data.py --games 16000 --workers 8 --out data/plan16k --seed 0 --plan-nodes 2000
    python jepa/generate_data.py --games 4000 --workers 8 --out data/dagger --seed 1 --plan-nodes 2000 --agent submission --keep 1.0

With --agent (DAgger): that agent plays every game against --opponent (default bot:guess-sf-16x1000;
a comma-separated list picks one per game; "self" is a second copy of the agent, and then both
sides' positions are kept; --random-plies N plays N random moves first),
on a random color, and only the agent's own positions are kept and labelled; the agent's move is
played, not the teacher's.

Writes one .npz shard per worker with
    x       uint8 [N, 22, 8, 8]   fogged input planes (see agents/baseline/features.py)
    y       int16 [N]             teacher move index
    legal   uint8 [N, 512]        packed bit mask of legal move indices
    full_x  uint8 [N, 176]        packed full-board planes (22 x 64 bits) of the position itself
    cand    int16 [N, K]          candidate move indices; cand[:, 0] is the teacher move
    next_x  uint8 [N, K, 176]     packed full-board planes after each candidate
and, with --plan-nodes > 0 (planning labels, from a second Stockfish so the teacher labels above
are unchanged), for the real board after each candidate with the opponent to move:
    value     float32 [N, K]       cp_to_value(cp): 0 lost .. 1 won, for the player to move now
    cp        int16 [N, K]         Stockfish score in centipawns (mate +-(9000 - plies), king capture +-10000)
    reply_x   uint8 [N, K, 176]    packed full-board planes after the opponent's best reply
    value_ok  bool [N, K]          False where Stockfish failed (skip in training)
"""
import argparse
import importlib.util
import multiprocessing as mp
import os
import random
import sys

import chess
import chess.engine
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "agents", "baseline"))
from features import N_PLANES, ORDER, encode, legal_indices, move_index, orient  # noqa: E402
from fow.bots import make_bot, stockfish_path  # noqa: E402
from fow.game import Game  # noqa: E402
from fow.memory import Memory  # noqa: E402

# Reuse the course generator's matchups and teacher, so the games and labels match it exactly.
_spec = importlib.util.spec_from_file_location(
    "imitation_generate_data", os.path.join(ROOT, "baselines", "imitation", "generate_data.py"))
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
MATCHUPS, teacher_move = _base.MATCHUPS, _base.teacher_move

K = 4  # candidate moves per position: the teacher move plus K - 1 random legal moves


def encode_full(board: chess.Board, color: str) -> np.ndarray:
    """The whole real board in the same 22 planes as features.encode, seen from `color`:
    every enemy piece visible, every square visible, no memory, no lost square."""
    me = chess.WHITE if color == "white" else chess.BLACK
    x = np.zeros((N_PLANES, 64), np.uint8)
    for sq, piece in board.piece_map().items():
        plane = ORDER.index(piece.symbol().upper()) + (0 if piece.color == me else 6)
        x[plane, orient(sq, color)] = 1
    x[12] = 1
    if board.has_kingside_castling_rights(me):
        x[19] = 1
    if board.has_queenside_castling_rights(me):
        x[20] = 1
    return x.reshape(N_PLANES, 8, 8)


def board_after(board: chess.Board, uci: str) -> chess.Board:
    """A copy of the real board with one move played; the original board is not changed."""
    after = board.copy(stack=False)
    after.push(chess.Move.from_uci(uci))
    return after


def candidates(teacher: int, idx_to_uci: dict, crng: random.Random) -> list:
    """The teacher move index first, then K - 1 other legal move indices chosen at random.
    With fewer legal moves than K, the teacher index fills the remaining slots."""
    others = [i for i in idx_to_uci if i != teacher]
    picks = crng.sample(others, min(K - 1, len(others)))
    picks += [teacher] * (K - 1 - len(picks))
    return [teacher] + picks


KING_CP = 10000   # centipawn code for a king capture (fog-of-war rule), above any mate score
MATE_CP = 9000    # mate in N is stored as +-(MATE_CP - N plies)
CP_SCALE = 400    # Elo-style curve: value = 1 / (1 + 10 ** (-cp / CP_SCALE)); +400 cp ~ 0.91


def cp_to_value(cp: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-cp / CP_SCALE))


def plan_labels(engine, after: chess.Board, me: bool, nodes: int):
    """Planning labels for the real board right after my move (opponent to move).
    Returns (value, cp, reply_board, ok): cp = Stockfish's score for me in centipawns (mates
    as +-(MATE_CP - plies)), value = cp_to_value(cp) (0 lost .. 1 won), reply_board = the real
    board after the opponent's best reply. Fog-of-war rules first, as in the course teacher:
    their king already captured -> +KING_CP; my king capturable -> -KING_CP with that capture
    as the reply."""
    if after.king(not me) is None:
        return 1.0, KING_CP, after, True
    my_king = after.king(me)
    attackers = after.attackers(not me, my_king)
    if attackers:
        frm = min(attackers)
        promo = (chess.QUEEN if after.piece_type_at(frm) == chess.PAWN
                 and chess.square_rank(my_king) in (0, 7) else None)
        reply = after.copy(stack=False)
        reply.push(chess.Move(frm, my_king, promotion=promo))
        return 0.0, -KING_CP, reply, True
    try:
        info = engine.analyse(after.copy(stack=False), chess.engine.Limit(nodes=nodes))
        cp = int(info["score"].pov(me).score(mate_score=MATE_CP))
        reply = after.copy(stack=False)
        pv = info.get("pv") or []
        if pv:
            reply.push(pv[0])
        return cp_to_value(cp), cp, reply, True
    except Exception:
        return 0.5, 0, after, False


def load_agent(agent_dir: str):
    """Load an agent folder the way the tournament host does (its own features.py and model.py),
    on CPU."""
    for name in ("features", "model"):
        sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location("dagger_agent", os.path.join(agent_dir, "agent.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Agent(agent_dir, "cpu")


def worker(args):
    wid, n_games, nodes, keep, out, seed, *rest = args
    plan_nodes = rest[0] if rest else 0
    agent_dir = rest[1] if len(rest) > 1 else None
    opponent = rest[2] if len(rest) > 2 else "bot:guess-sf-16x1000"
    random_plies = rest[3] if len(rest) > 3 else 0
    opponents = opponent.split(",")
    rng = random.Random(seed + wid)                      # the same stream as the course generator
    crng = random.Random(1_000_003 * (seed + 1) + wid)  # a separate stream for the candidates
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path())
    engine.configure({"Threads": 1, "Hash": 16})
    planner = None
    if plan_nodes > 0:                                   # a second engine: the teacher's hash is untouched
        planner = chess.engine.SimpleEngine.popen_uci(stockfish_path())
        planner.configure({"Threads": 1, "Hash": 16})
    agent = load_agent(agent_dir) if agent_dir else None
    agent2 = load_agent(agent_dir) if agent_dir and "self" in opponents else None
    bots = {}
    xs, ys, legals, fulls, cands, nexts = [], [], [], [], [], []
    values, cps, replies, oks = [], [], [], []
    for g in range(n_games):
        if agent is None:
            a, b = rng.choice(MATCHUPS)
            if rng.random() < 0.5:
                a, b = b, a
            for spec in (a, b):
                if spec not in bots:
                    bots[spec] = make_bot(spec)
            players = {"white": bots[a], "black": bots[b]}
            players["white"].reset("white", rng.randrange(1 << 30))
            players["black"].reset("black", rng.randrange(1 << 30))
            learner = None
        else:
            opp = opponents[0] if len(opponents) == 1 else rng.choice(opponents)
            learner = "white" if rng.random() < 0.5 else "black"
            other = "black" if learner == "white" else "white"
            if opp == "self":
                players = {learner: agent, other: agent2}
            else:
                if opp not in bots:
                    bots[opp] = make_bot(opp)
                players = {learner: agent, other: bots[opp]}
            players[learner].reset(learner, rng.randrange(1 << 30))
            players[other].reset(other, rng.randrange(1 << 30))
            if opp == "self":
                learner = "both"
        mem = {"white": Memory(), "black": Memory()}
        game = Game()
        if agent is not None and random_plies:
            for _ in range(random_plies):
                if game.over:
                    break
                game.play(rng.choice(game.legal_uci()))
        while not game.over:
            obs = game.observation()
            c = obs["color"]
            mem[c].update(obs)
            if (learner is None or learner == "both" or c == learner) and rng.random() < keep:
                label = teacher_move(engine, game, nodes)
                if label is not None:
                    if len(label) == 5:
                        label = label[:4] + "q"
                    idx_to_uci = legal_indices(obs)
                    mask = np.zeros(64 * 64, np.uint8)
                    mask[list(idx_to_uci)] = 1
                    t = move_index(label, c)
                    cand = candidates(t, idx_to_uci, crng)
                    afters = [board_after(game.board, idx_to_uci[i]) for i in cand]
                    xs.append(encode(obs, mem[c].last_seen))
                    ys.append(t)
                    legals.append(np.packbits(mask))
                    fulls.append(np.packbits(encode_full(game.board, c)))
                    cands.append(cand)
                    nexts.append(np.stack([np.packbits(encode_full(b_, c)) for b_ in afters]))
                    if planner is not None:
                        me = chess.WHITE if c == "white" else chess.BLACK
                        labels = [plan_labels(planner, b_, me, plan_nodes) for b_ in afters]
                        values.append([v for v, _, _, _ in labels])
                        cps.append([cp for _, cp, _, _ in labels])
                        replies.append(np.stack([np.packbits(encode_full(r, c)) for _, _, r, _ in labels]))
                        oks.append([ok for _, _, _, ok in labels])
            game.play(players[c].act(obs))
        if (g + 1) % 50 == 0:
            print(f"worker {wid}: {g + 1}/{n_games} games, {len(ys)} positions", flush=True)
    engine.quit()
    if planner is not None:
        planner.quit()
    for bot in bots.values():
        bot.close()
    arrays = dict(x=np.stack(xs), y=np.array(ys, np.int16), legal=np.stack(legals),
                  full_x=np.stack(fulls), cand=np.array(cands, np.int16), next_x=np.stack(nexts))
    if planner is not None:
        arrays.update(value=np.array(values, np.float32), cp=np.array(cps, np.int16),
                      reply_x=np.stack(replies),
                      value_ok=np.array(oks, bool))
    np.savez_compressed(os.path.join(out, f"shard_{seed}_{wid}.npz"), **arrays)
    return len(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--nodes", type=int, default=5000, help="Stockfish nodes per label")
    ap.add_argument("--keep", type=float, default=0.5, help="fraction of positions kept")
    ap.add_argument("--plan-nodes", type=int, default=0,
                    help="Stockfish nodes per planning label (value + reply); 0 = no planning labels")
    ap.add_argument("--agent", default=None,
                    help="DAgger: agent folder that plays every game (on CPU); only its positions are kept")
    ap.add_argument("--opponent", default="bot:guess-sf-16x1000",
                    help="the agent's opponent with --agent; a comma-separated list picks one per game; self = the agent itself")
    ap.add_argument("--random-plies", type=int, default=0, help="with --agent: random moves before the players take over")
    ap.add_argument("--out", default="data/jepa")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    per = [args.games // args.workers + (1 if i < args.games % args.workers else 0) for i in range(args.workers)]
    jobs = [(i, per[i], args.nodes, args.keep, args.out, args.seed, args.plan_nodes, args.agent, args.opponent, args.random_plies)
            for i in range(args.workers)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        n = sum(pool.map(worker, jobs))
    print(f"wrote {n} positions to {args.out}")


if __name__ == "__main__":
    main()
