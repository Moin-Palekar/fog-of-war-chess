# Submission self-check report (entry-2)

Audit against SUBMISSION_SELF_CHECK.md (Nov 11 announcement), run on 2026-11-17.

- **Release:** `entry-2`, commit `ec8b324d12e6088c250ae5dfa482cb985fbb16d2`
- **Environment:** fresh clone of the release, Python 3.11.16, torch 2.15.0 (see `requirements-lock.txt`),
  MacBook Air (Apple Silicon), CPU
- **Declared device:** cpu
- **Commands run (all exited successfully):**
  - `python -m fow.params submission`
  - `python -m fow.validate submission --device cpu --games 10`
  - `python -m fow.arena submission bot:random bot:greedy --games 4 --device cpu --workers 1 --official`
    (run twice, in two fresh processes, outputs compared game by game)
  - `bash reproduce.sh` (in a separate fresh clone of `entry-2`)

| Check | Status | Evidence or remaining work |
|---|---|---|
| Declared tournament device | PASS | `submission/MODEL.md`: `- **Tournament device:** cpu`; all checks run with `--device cpu` |
| API, both colors, reset, and fresh starts | PASS | `agent.py` is the course baseline's, unchanged: loads `config.json` and weights relative to `agent_dir`, `eval()` and `no_grad`, board flipped for Black and moves mapped back, memory cleared in `reset`. Played both colours in validate and arena. Two arena runs in fresh processes produced identical moves in all 8 games |
| Required files, allowed formats, and non-weight size | PASS | Validator: non-weight files 6 KB (limit 5120 KB); only `weights/model.safetensors` |
| Parameter count and weight checksums | PASS | 314,057 parameters (< 250,000,000); SHA-256 `6f722bef109f872a7231eaec995a38189c90f450fe6630e298277e9102f73afe` matches `MODEL.md`; file present in the fresh clone |
| Counted FLOPs and maximum-workload review | PASS | One forward pass per move, no search or sampling, so the workload is fixed: measured mean = max = 3.99e7 FLOPs (0.004% of 1e12) |
| Official move-time and load limits | PASS (local) | Local CPU: load 0.7 s, max move 580 ms. Official tournament CPU hardware not yet announced |
| Exact runtime and CPU resource allowance | NEEDS STAFF INFORMATION | Runtime versions and per-agent CPU allowance not announced. The agent uses one CPU thread (`torch.set_num_threads(1)`) |
| GPU validation and memory for CUDA entries | NOT APPLICABLE | CPU-only entry |
| Seeded replay and state isolation | PASS | Validator replay: same moves. Fresh-process check: 8/8 games identical. `reset` creates a new memory each game |
| Inference-policy and dependency review | PASS | Static review: moves chosen only by the network's scores; plain code only encodes the observation and keeps a last-seen memory of this game (`fow/memory.py`). No files written, no network access, no extra threads or processes. Imports: torch, numpy, safetensors, `fow` |
| Model card and reproduction documentation | PASS | `MODEL.md`, `REPRODUCE.md`, `reproduce.sh` describe the same pipeline (16,000 games, `--workers 8`, seed 0, 8 epochs), with hardware and times |
| Full reproduction and strength comparison | PASS (on Mac) | `bash reproduce.sh` from a fresh clone of `entry-2` (MacBook Air, CPU): 42.5 min end to end (12:15 to 12:58), VALID, rebuilt weights byte-identical to the entry (SHA-256 `6f722bef...2f73afe` for both), so no strength difference is possible. Not yet run on Sol |
| Repository access, release, and AI disclosure | PASS | Private repo; collaborators 3rdAT, Slash0BZ, cse598topicsintrodlasu-bz (all accepted); release `entry-2`; `AI_USE.md` and commit trailers |

Arena results were ordinary wins and losses; all 8 games ended by king capture, with no agent errors,
failed resets, illegal moves or limit forfeits in the logs. A VALID result alone is not an overall
certification; the checks marked NEEDS STAFF INFORMATION remain open, and reproduction has not yet
been run on Sol.

AI help: Claude ran the audit with me and drafted this report from the command outputs.