# Submission self-check report (entry-4)

Audit against SUBMISSION_SELF_CHECK.md (Nov 11 announcement), run on 2026-12-01.

- **Release:** `entry-4`, commit `9c883aaec12374f64ee0228a662ab9d7193d99e3`
- **Environment:** fresh clone of the release, Python 3.11.16, torch 2.15.0 (see `requirements-lock.txt`),
  MacBook Air (Apple Silicon), CPU
- **Declared device:** cpu
- **Commands run (all exited successfully):**
  - `python -m fow.params submission`
  - `python -m fow.validate submission --device cpu --games 10`
  - `python -m fow.arena submission bot:random bot:greedy --games 4 --device cpu --workers 1 --official`
    (run twice, in two fresh processes, outputs compared game by game)
  - `bash reproduce.sh` (in a separate fresh clone of commit `364637f`, whose pipeline files are the same
    as `entry-4`'s; the later commits changed documentation and added opt-in generator options
    (`--random-plies`, several opponents) that `reproduce.sh` does not use, and tests confirm the
    generator's output is unchanged without them)

| Check | Status | Evidence or remaining work |
|---|---|---|
| Declared tournament device | PASS | `submission/MODEL.md`: `- **Tournament device:** cpu`; all checks run with `--device cpu` |
| API, both colors, reset, and fresh starts | PASS | `agent.py` loads `config.json` and weights relative to `agent_dir`, `eval()` and `no_grad`, board flipped for Black via `features.py` (course encoding) and moves mapped back, memory cleared in `reset`. Played both colours in validate and arena. Two arena runs in fresh processes produced identical moves in all 8 games |
| Required files, allowed formats, and non-weight size | PASS | Validator: non-weight files 12 KB (limit 5120 KB); only `weights/model.safetensors` |
| Parameter count and weight checksums | PASS | 430,402 parameters (< 250,000,000; < 1M, so the maximum size bonus); SHA-256 `894285f0461258b9c9739bca3f752060949d1686bd32ffa2af120da8be419008` matches `MODEL.md`; file present in the fresh clone |
| Counted FLOPs and maximum-workload review | PASS | Measured mean 1.1e8, max 1.64e8 FLOPs per move. The workload grows with the number of legal moves: one encoder and uncovering pass (about 4.5e7 FLOPs) plus, per legal move, the after-move network and two heads (about 1.7e6 FLOPs). Even at 300 legal moves (more than any chess position allows), about 5.6e8 FLOPs = 0.06% of 1e12. No search or sampling |
| Official move-time and load limits | PASS (local) | Local CPU: load 0.7 s, mean move 9.6 ms, max 515 ms. Official tournament CPU hardware not yet announced |
| Exact runtime and CPU resource allowance | NEEDS STAFF INFORMATION | Runtime versions and per-agent CPU allowance not announced. The agent uses one CPU thread (`torch.set_num_threads(1)`) |
| GPU validation and memory for CUDA entries | NOT APPLICABLE | CPU entry. (Training used the Apple GPU; inference is CPU.) |
| Seeded replay and state isolation | PASS | Validator replay: same moves. Fresh-process check: 8/8 games identical. `reset` creates a new memory each game |
| Inference-policy and dependency review | PASS | Static review: moves chosen only by the network (policy log-probability + 5 x value over the legal moves); plain code only encodes the observation and keeps a last-seen memory of this game (`fow/memory.py`). No files written, no network access, no extra threads or processes. Imports: torch, numpy, safetensors, `fow` |
| Model card and reproduction documentation | PASS | `MODEL.md`, `REPRODUCE.md`, `reproduce.sh` describe the same chain (16,000 bot games; first model; 8,000 DAgger games vs `bot:guess-sf-32x4000`; final model; `--workers 8`, seeds 0 and 1, 8 epochs), with hardware and times |
| Full reproduction and strength comparison | PASS (on Mac) | `bash reproduce.sh` from a fresh clone (MacBook Air, data on 8 CPU workers, training on the Apple GPU): 6.5 hours end to end with other jobs running (about 5.3 hours alone). Byte-identical at every stage: first model `c00afb7e...` (entry-3), the same 162,135 DAgger positions, final weights `894285f0...` = the entry. VALID. Rebuild rated 1385 [1366, 1402] vs the entry's 1395 [1376, 1405] with the same command (the Stockfish-based bots are not exactly repeatable). Not yet run on Sol or a CUDA GPU, where training may not be bit-identical |
| Repository access, release, and AI disclosure | PASS | Private repo; collaborators 3rdAT, Slash0BZ, cse598topicsintrodlasu-bz; release `entry-4`; `AI_USE.md` and commit trailers |

Arena results were ordinary wins and losses; all 8 games ended by king capture, with no agent errors,
failed resets, illegal moves or limit forfeits in the logs. A VALID result alone is not an overall
certification; the checks marked NEEDS STAFF INFORMATION remain open, and reproduction has not yet
been run on Sol.

AI help: wording and analysis were AI-assisted.
