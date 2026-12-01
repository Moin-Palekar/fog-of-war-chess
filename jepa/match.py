"""Head-to-head match between two of my agents, made fair for deterministic agents.

Two deterministic agents always replay the same game from the normal start, so each game here
starts from a different opening: a few random legal moves (seeded), then the agents play. Every
opening is played twice with colors swapped, so neither agent gets a better opening or color.
No Stockfish is involved, so the games are fully reproducible.

    python jepa/match.py runs/agent_plan1_jepa_dag runs/agent_plan1_none_dag --openings 1000

Prints agent A's score, the Elo difference A - B, and a 95% interval from a bootstrap over
openings. An agent against itself scores exactly 0.5 (a sanity check).
"""
import argparse
import importlib.util
import math
import multiprocessing as mp
import os
import random
import sys

import numpy as np

from fow.game import Game

_AGENTS = {}


def get_agent(agent_dir):
    """Load an agent folder once per process, the way the tournament host does, on CPU."""
    if agent_dir not in _AGENTS:
        for name in ("features", "model"):
            sys.modules.pop(name, None)
        spec = importlib.util.spec_from_file_location(f"match_agent_{len(_AGENTS)}", os.path.join(agent_dir, "agent.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _AGENTS[agent_dir] = module.Agent(agent_dir, "cpu")
    return _AGENTS[agent_dir]


def opening(seed, plies):
    rng = random.Random(seed)
    game = Game()
    for _ in range(plies):
        if game.over:
            break
        game.play(rng.choice(game.legal_uci()))
    return game


def play(job):
    seed, plies, a_dir, b_dir, a_color = job
    game = opening(seed, plies)
    if game.over:
        return seed, a_color, None
    b_color = "black" if a_color == "white" else "white"
    players = {a_color: get_agent(a_dir), b_color: get_agent(b_dir)}
    players[a_color].reset(a_color, seed)
    players[b_color].reset(b_color, seed)
    while not game.over:
        obs = game.observation()
        game.play(players[obs["color"]].act(obs))
    return seed, a_color, game.score(a_color)


def elo(score):
    score = min(max(score, 1e-6), 1 - 1e-6)
    return -400 * math.log10(1 / score - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--openings", type=int, default=1000)
    ap.add_argument("--plies", type=int, default=4, help="random plies before the agents take over")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    jobs = [(args.seed * 1_000_000 + i, args.plies, args.a, args.b, color)
            for i in range(args.openings) for color in ("white", "black")]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(play, jobs, chunksize=8)
    pairs = {}
    for seed, _, score in results:
        if score is not None:
            pairs.setdefault(seed, []).append(score)
    per_opening = np.array([sum(v) / 2 for v in pairs.values() if len(v) == 2])
    games = [s for v in pairs.values() if len(v) == 2 for s in v]
    wins, draws, losses = games.count(1.0), games.count(0.5), games.count(0.0)
    mean = float(per_opening.mean())
    boot = np.random.default_rng(0).integers(0, len(per_opening), (2000, len(per_opening)))
    lo, hi = np.percentile(per_opening[boot].mean(1), [2.5, 97.5])
    print(f"{len(per_opening)} openings, {len(games)} games: A wins {wins}, draws {draws}, losses {losses}")
    print(f"A score {mean:.3f} [{lo:.3f}, {hi:.3f}]; Elo A - B {elo(mean):+.0f} [{elo(lo):+.0f}, {elo(hi):+.0f}]")


if __name__ == "__main__":
    main()
