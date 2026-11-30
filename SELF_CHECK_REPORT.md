# Submission self-check report (entry-3)

Audit against SUBMISSION_SELF_CHECK.md (Nov 11 announcement), run on 2026-11-30.

- **Release:** `entry-3`, commit `08fa7798262dbddc94a793d61d729959906d3d26`
- **Environment:** fresh clone of the release, Python 3.11.16, torch 2.15.0 (see `requirements-lock.txt`),
  MacBook Air (Apple Silicon), CPU
- **Declared device:** cpu
- **Commands run (all exited successfully):**
  - `python -m fow.params submission`
  - `python -m fow.validate submission --device cpu --games 10`
  - `python -m fow.arena submission bot:random bot:greedy --games 4 --device cpu --workers 1 --official`
    (run twice, in two fresh processes, outputs compared game by game)
  - `bash reproduce.sh` (in a separate fresh clone of commit `929c6f7`, whose pipeline files are the same
    as `entry-3`'s; later commits changed documentation and added an opt-in `--agent` option to the
    generator that `reproduce.sh` does not use, and the generator tests confirm its default output is unchanged)

| Check | Status | Evidence or remaining work |
|---|---|---|
| Declared tournament device | PASS | `submission/MODEL.md`: `- **Tournament device:** cpu`; all checks run with `--device cpu` |
| API, both colors, reset, and fresh starts | PASS | `agent.py` loads `config.json` and weights relative to `agent_dir`, `eval()` and `no_grad`, board flipped for Black via `features.py` (course encoding) and moves mapped back, memory cleared in `reset`. Played both colours in validate and arena. Two arena runs in fresh processes produced identical moves in all 8 games |
| Required files, allowed formats, and non-weight size | PASS | Validator: non-weight files 11 KB (limit 5120 KB); only `weights/model.safetensors` |
| Parameter count and weight checksums | PASS | 430,402 parameters (< 250,000,000; < 1M, so the maximum size bonus); SHA-256 `c00afb7eba8dc3787e6225d60cba300c3b70412f70d27b5edd415fdbbc7ca5ac` matches `MODEL.md`; file present in the fresh clone |
| Counted FLOPs and maximum-workload review | PASS | Measured mean 1.06e8, max 1.44e8 FLOPs per move. The workload grows with the number of legal moves: one encoder and uncovering pass (about 4.5e7 FLOPs) plus, per legal move, the after-move network and two heads (about 1.7e6 FLOPs). This matches the measured mean (about 36 legal moves). Even at 300 legal moves (more than any chess position allows), about 5.6e8 FLOPs = 0.06% of 1e12. No search or sampling |
| Official move-time and load limits | PASS (local) | Local CPU: load 0.7 s, mean move 10.5 ms, max 516 ms. Official tournament CPU hardware not yet announced |
| Exact runtime and CPU resource allowance | NEEDS STAFF INFORMATION | Runtime versions and per-agent CPU allowance not announced. The agent uses one CPU thread (`torch.set_num_threads(1)`) |
| GPU validation and memory for CUDA entries | NOT APPLICABLE | CPU entry. (Training used the Apple GPU; inference is CPU.) |
| Seeded replay and state isolation | PASS | Validator replay: same moves. Fresh-process check: 8/8 games identical. `reset` creates a new memory each game. In 3,000-game ratings repeated on identical weights, every game that differed first differed at a Stockfish-based bot's move, never at the agent's |
| Inference-policy and dependency review | PASS | Static review: moves chosen only by the network (policy log-probability + 5 x value over the legal moves); plain code only encodes the observation and keeps a last-seen memory of this game (`fow/memory.py`). No files written, no network access, no extra threads or processes. Imports: torch, numpy, safetensors, `fow` |
| Model card and reproduction documentation | PASS | `MODEL.md`, `REPRODUCE.md`, `reproduce.sh` describe the same pipeline (16,000 games, `--workers 8`, seed 0, `--plan-nodes 2000`, `train_plan.py --plan-steps 1 --aux jepa`, 8 epochs), with hardware and times |
| Full reproduction and strength comparison | PASS (on Mac) | `bash reproduce.sh` from a fresh clone (MacBook Air, data on 8 CPU workers, training on the Apple GPU): 70 min end to end (10:07 to 11:16), VALID, rebuilt weights byte-identical to the entry (SHA-256 `c00afb7e...7ca5ac` for both). Rating of the rebuild: 1320 [1307, 1331] vs the entry's 1339 [1324, 1354] with the same command; the difference comes from the bots (see replay row). Not yet run on Sol or a CUDA GPU, where training may not be bit-identical |
| Repository access, release, and AI disclosure | PASS | Private repo; collaborators 3rdAT, Slash0BZ, cse598topicsintrodlasu-bz; release `entry-3`; `AI_USE.md` (updated: states which code Claude wrote) and commit trailers |

Arena results were ordinary wins and losses; all 8 games ended by king capture, with no agent errors,
failed resets, illegal moves or limit forfeits in the logs. A VALID result alone is not an overall
certification; the checks marked NEEDS STAFF INFORMATION remain open, and reproduction has not yet
been run on Sol.

AI help: Claude ran the audit with me and drafted this report from the command outputs.
