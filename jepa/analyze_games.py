"""Why does the agent win and lose? Replays arena game records and classifies the games.

Usage
    python -m fow.arena submission bot:guess-sf-16x1000 --official --games 1000 --workers 8 --seed 7 --out runs/games_e5_sf16.jsonl
    python jepa/analyze_games.py runs/games_e5_sf16.jsonl --agent submission

For every game it replays the moves with the official rules (fow.game) and records, from the
agent's point of view:
- how the game ended (won by king capture, lost by king capture, draw, forfeit);
- for each loss by king capture, the agent's last position before the loss:
    * was its king already attacked before it moved, or did its last move create the attack;
    * could the agent see the attacking piece (was it among the visible enemy pieces);
- missed wins: turns where the agent could capture the enemy king and played something else;
- example losses (move number, full-board FEN, attacker) to look at by hand.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import chess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fow.game import Game  # noqa: E402

PIECE_NAME = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop",
              chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king"}


def agent_color(rec: dict, agent: str) -> str | None:
    def match(name: str) -> bool:
        return name == agent or os.path.basename(os.path.normpath(name)) == os.path.basename(os.path.normpath(agent))
    if match(rec["white"]):
        return "white"
    if match(rec["black"]):
        return "black"
    return None


def analyze_game(rec: dict, color: str) -> dict:
    me = chess.WHITE if color == "white" else chess.BLACK
    g = Game()
    out = {"missed_wins": 0, "agent_moves": 0, "loss": None}
    last = None  # state before the agent's most recent move
    for i, uci in enumerate(rec["moves"]):
        b = g.board
        if b.turn == me:
            out["agent_moves"] += 1
            obs = g.observation()
            king_caps = [m for m in g.legal_uci()
                         if b.piece_type_at(chess.parse_square(m[2:4])) == chess.KING]
            if king_caps and uci not in king_caps:
                out["missed_wins"] += 1
            ksq = b.king(me)
            last = {
                "ply": i,
                "fen_before": b.fen(),
                "visible_enemy": set(obs["enemy"]),
                "attacked_before": bool(ksq is not None and b.attackers(not me, ksq)),
                "move": uci,
                "king_moved": ksq is not None and chess.parse_square(uci[:2]) == ksq,
            }
        else:
            mv = chess.Move.from_uci(uci)
            if b.piece_type_at(mv.to_square) == chess.KING and b.color_at(mv.to_square) == me and last:
                attacker_sq = chess.square_name(mv.from_square)
                out["loss"] = {
                    "ply": i,
                    "move_number": i // 2 + 1,
                    "fen_at_loss": b.fen(),
                    "fen_before_agent_move": last["fen_before"],
                    "agent_last_move": last["move"],
                    "attacker": PIECE_NAME[b.piece_type_at(mv.from_square)],
                    "attacker_square": attacker_sq,
                    "attacker_visible": attacker_sq in last["visible_enemy"],
                    "attacked_before": last["attacked_before"],
                    "king_moved": last["king_moved"],
                }
        g.play(uci)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records", nargs="+", help="arena --out JSONL files")
    ap.add_argument("--agent", default="submission", help="the agent's name as given to the arena")
    ap.add_argument("--examples", type=int, default=5, help="example losses to print")
    a = ap.parse_args(argv)

    ends, kinds, attackers = Counter(), Counter(), Counter()
    missed, missed_games, moves, n = 0, 0, 0, 0
    examples = []
    lengths = {"win": [], "loss": [], "draw": []}
    for path in a.records:
        for line in open(path):
            rec = json.loads(line)
            color = agent_color(rec, a.agent)
            if color is None:
                continue
            n += 1
            res = rec["result"]
            won = (res == "1-0") == (color == "white") and res != "1/2-1/2"
            outcome = "draw" if res == "1/2-1/2" else ("win" if won else "loss")
            term = rec["termination"]
            ends[f"{outcome}: {term}"] += 1
            lengths[outcome].append(rec["plies"])
            info = analyze_game(rec, color)
            missed += info["missed_wins"]
            missed_games += info["missed_wins"] > 0
            moves += info["agent_moves"]
            L = info["loss"]
            if outcome == "loss" and L:
                when = "king already attacked" if L["attacked_before"] else (
                    "king moved into attack" if L["king_moved"] else "last move exposed king")
                seen = "attacker visible" if L["attacker_visible"] else "attacker hidden"
                kinds[f"{when}, {seen}"] += 1
                attackers[L["attacker"]] += 1
                if len(examples) < a.examples:
                    examples.append((rec["seed"], color, L))

    if not n:
        sys.exit(f"no games found for agent {a.agent!r}")
    print(f"{n} games for {a.agent}")
    print("\nHow games ended (agent's view):")
    for k, v in sorted(ends.items(), key=lambda x: -x[1]):
        print(f"  {v:5d}  {100 * v / n:5.1f}%  {k}")
    losses = sum(kinds.values())
    if losses:
        print(f"\nLosses by king capture ({losses}), agent's last move before the loss:")
        for k, v in sorted(kinds.items(), key=lambda x: -x[1]):
            print(f"  {v:5d}  {100 * v / losses:5.1f}%  {k}")
        print("  attacking piece: " + ", ".join(f"{p} {c}" for p, c in attackers.most_common()))
    print(f"\nMissed wins (could capture the enemy king, did not): {missed} turns in {missed_games} games,"
          f" out of {moves} agent moves")
    for k, v in lengths.items():
        if v:
            plural = {"win": "wins", "loss": "losses", "draw": "draws"}[k]
            print(f"  mean length of {plural}: {sum(v) / len(v):.0f} plies ({len(v)} games)")
    if examples:
        print("\nExample losses:")
        for seed, color, L in examples:
            print(f"  seed {seed}, agent {color}, move {L['move_number']}: agent played {L['agent_last_move']},"
                  f" {L['attacker']} on {L['attacker_square']} took the king"
                  f" ({'visible' if L['attacker_visible'] else 'hidden'},"
                  f" {'already attacked' if L['attacked_before'] else 'new attack'})")
            print(f"    board before the agent's move: {L['fen_before_agent_move']}")


if __name__ == "__main__":
    main()
