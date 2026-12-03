# Self-check report: entry-5

Release: entry-5 (commit 141df5f). Audited Dec 2, 2026 from a fresh clone of the tag.

## Reproduction
- Fresh clone at commit 84d5d77, bash reproduce.sh on an M-series MacBook Air (MPS), about 11 h 10 min end to end.
- Stage hashes all matched: stage 1 c00afb7e, stage 2 cea9c3f1, final e7fde346.
- Commits after 84d5d77 change only docs, the journal and an analysis script, not the training code or the weights.

## Checks on the released tag
- Parameters (python -m fow.params submission): 806,466 total, under 1M.
- Validation (python -m fow.validate submission): VALID. Per move: mean 22.9 ms, 95th percentile 16.3 ms; max 1042 ms on the first move (model load).
- FLOPs per move: mean about 1.55e8, max about 1.9e8 measured. Worst case with about 300 legal moves is about 6e8, about 0.06% of the 1e12 budget.
- Weights SHA-256: e7fde346b43b7f3d406710e9a2747217949919709080ac6305a5364566aa6ce8 (matches the reproduction).
- Determinism: the same 10 official games against bot:greedy (--official, seed 5) played twice gave identical records apart from timing. Result 10/10.

## Rules
- Training used Stockfish as a teacher, the course bots and self-play only. No FoW-specific engines, models or game collections by others, and no other students' work.
- AI use is described in AI_USE.md.
