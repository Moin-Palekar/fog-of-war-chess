# Project journal

One entry per experiment or decision, newest at the bottom. Write it as you go, not at the end.
This is where the evidence for your grade lives (see docs/GRADING.md).

## Template

### YYYY-MM-DD: short title
- **Question / hypothesis:** what you expect and why.
- **Commit:** the commit hash the experiment ran at, and what you changed.
- **Setup:** data, model size, training compute (GPU-hours), games played for evaluation.
- **Result:** numbers with intervals (for example `fow.arena` ratings), plus anything you saw in games.
- **Decision:** what you will do next, and why.
- **AI help:** what an assistant did for this entry, if anything.

---

### 2026-11-15: late start and repository setup
- **Context:** I had misunderstood what the project was about. I thought it was to build any
  deep learning project, so I initially planned motion prediction tested on the nuScenes dataset
  used in autonomous driving. When I reread an announcement I had missed, I realized the project
  is the Fog-of-War chess agent; the TA confirmed this by email on Nov 13. So this repository and
  its history start on Nov 15.
- **Commit:** 1ea4d67 (adds the tournament device line to submission/MODEL.md).
- **Setup:** The template has no "Use this template" button, so the repository was created by
  cloning the course repository and running `gh repo create --private` (the course's 6 commits
  are kept; mine start at 1ea4d67). `upstream` points at the course repository for fixes.
  Python 3.11.16 venv, `pip install -e ".[baseline,dev]"` (torch 2.15.0), 11 tests pass,
  Stockfish 19 (Homebrew). Collaborators: 3rdAT, Slash0BZ, cse598topicsintrodlasu-bz.
- **Result:** `python -m fow.validate submission --device cpu --games 10`: VALID, 314,057
  parameters, 10/10 wins vs bot:random, identical replay, 3.99e7 FLOPs per move.
  Released as `entry-1` (unchanged baseline weights) as a safety net for the pre-tournament.
- **Decision:** Keep the unchanged baseline as a valid entry first, so the pre-tournament is
  covered, then reproduce its rating and run one controlled experiment before Nov 17.
- **AI help:** Claude gave the setup commands, drafted the factual lines and the decision line,
  and refined the wording of my context line.

### 2026-11-15: reproduced the baseline
- **Question / hypothesis:** The shipped baseline should rate close to the course's ~1217.
- **Commit:** 1ea4d67 (baseline weights unchanged).
- **Setup:** `python -m fow.arena submission bot:greedy bot:guess-sf-4x500 --games 100 --workers 4`,
  200 games on a MacBook Air CPU. guess-sf uses Stockfish 19 here.
- **Result:** 77/100 vs bot:greedy, 78/100 vs bot:guess-sf-4x500, all games ended by king
  capture. Rating **1246, 95% interval [1193, 1303]**; the course's 1217 is inside it.
- **Decision:** Use this as the reference point for the first experiment.
- **AI help:** Claude gave the command and drafted this entry from the arena output.

### 2026-11-17: does more training data help? (4,000 vs 16,000 games)
- **Question / hypothesis:** With more training data the network sees more instances of the
  patterns it needs to learn. Those patterns may be needed at test time, so more data gives it
  more patterns about how to play chess well. I expect the 16K model to rate higher than the
  4K model.
- **Commit:** b4bcf1c (no code changes; only `--games` differs).
- **Setup:** Data from `generate_data.py --workers 8 --seed 0`, both labelled by Stockfish 19 at
  5,000 nodes: 4,000 games gave 80,737 positions (4 min 15 s), 16,000 games gave 323,310
  positions (19 min 23 s), on a MacBook Air CPU. Both trained with `train.py --epochs 8 --seed 0
  --device cpu`, same 314,057-parameter network. With equal epochs the 16K model also gets about
  4x more training updates.
- **Result:** Rated in one round-robin, 100 games per pairing (`python -m fow.arena runs/agent_g16k
  runs/agent_g4k bot:greedy bot:guess-sf-4x500 --mode round-robin --games 100 --workers 8`).
  Validation match with teacher after 8 epochs: 4K 38.4% (train loss 1.456), 16K 40.2% (train
  loss 1.738). The 4K model's train loss kept falling while validation stayed flat from epoch 5,
  a sign of overfitting; the 16K model was still improving.
  Scores vs bots: 16K 86/100 vs greedy, 83/100 vs guess-sf-4x500; 4K 71/100 and 74/100.
  The head-to-head was 100/100 for 16K, but the 100 games contained only 2 distinct move
  sequences: both agents are deterministic, so each colour assignment replays the same game.
  I excluded the head-to-head and refit with `fow.elo` on the 500 games against the bots:
  **16K 1326 [1261, 1388], 4K 1200 [1150, 1242]**. The intervals do not overlap, so the 16K model
  is stronger by about 126 Elo. The retrained 4K model is consistent with the shipped baseline
  (1246 [1193, 1303]). Rating took 600 games on 8 workers, a few minutes (corrected on Nov 28: an
  earlier version of this line said about 25 minutes, which was wrong).
- **Decision:** My hypothesis that more data leads to better test-time performance held: the
  16K model is about 126 Elo stronger than the 4K model, with non-overlapping intervals. The 16K
  model becomes the entry. Next I will add more data to see if it keeps improving, then train
  with the JEPA framework to see if that is better, and rate models against the bots rather than
  against each other.
- **AI help:** Claude gave the commands, drafted the setup and result lines, refined the wording
  of my hypothesis and decision, and spotted that the head-to-head games repeated.

### 2026-11-27: pre-tournament result
- **Result:** entry-2 (16K model) rated **1231.2 raw Elo, 95% interval [1118.1, 1325.0]**, 19th of 31
  entries (course announcement, Nov 23). My local estimate against the reference bots was
  1326 [1261, 1388]; the intervals barely overlap, so the tournament rating is probably lower.
- **Interpretation:** The reference bots are probably easy to play against, and my classmates'
  agents are far better, so rating only against the bots overestimated my agent's strength.
- **Decision:** I will focus on the JEPA model, and later train on games against stronger
  opponents to see whether that closes the gap. I will also rate against a stronger bot
  (bot:guess-sf-16x1000), not only bot:greedy and bot:guess-sf-4x500.
- **AI help:** Claude compared the result with my local rating and refined the wording of my
  interpretation and decision.

### 2026-11-27: does the JEPA loss help? (same network with vs without the JEPA loss)
- **Question / hypothesis:** Training the predictor's predicted latent to match the latent of the
  full board after a move is played teaches it the consequence of each move on the board, which
  it can use at test time. The scoring head learns from Stockfish to score the predicted
  consequences of all candidate moves at test time. I expect the model trained with the JEPA
  loss to rate higher than the same network trained without it.
- **Commit:** 7d34581 (JEPA data generator, networks, training script and agent).
- **Setup:** Data from `jepa/generate_data.py --games 16000 --workers 8 --seed 0`: the same 323,310
  positions and Stockfish 19 labels as the 16K data, plus the full real board after 4 candidate
  moves per position (teacher move + 3 random legal moves); 19 min 17 s on a MacBook Air CPU.
  Two models (711,817 parameters each) trained with `jepa/train.py --epochs 8 --seed 0
  --device cpu`, identical except `--jepa-weight 1` (JEPA, 63 min) vs `--jepa-weight 0` (move loss
  only, 36 min). Both, and the 16K baseline as a reference, rated with `fow.arena` against
  bot:greedy, bot:guess-sf-4x500 and bot:guess-sf-16x1000, first 100 games per bot, then a second
  run with 300 games per bot (900 per model, about 20 s per run). Agents only played the bots,
  never each other.
- **Result:** Validation match with teacher after 8 epochs: JEPA 40.5% (best 40.7%, epoch 7),
  no JEPA 40.2% (best 40.9%, epoch 6, then falling: mild overfitting). The JEPA loss fell from
  0.288 to 0.116, so the predictor did learn to predict the board after a move.
  With 900 games per model: **JEPA 1312 [1289, 1339], no JEPA 1332 [1305, 1361], 16K baseline
  1305 [1285, 1330]**. Scores out of 300 vs greedy / guess-sf-4x500 / guess-sf-16x1000: JEPA
  246 / 239 / 202.5, no JEPA 257 / 245 / 202, 16K baseline 252 / 249 / 180. (The first run with
  100 games per bot gave 1308, 1351 and 1329, with wider intervals.) All three intervals
  overlap: no measurable difference. My hypothesis is not supported.
- **Interpretation:** The design that was built did not do what I intended. I wanted the agent to
  uncover the hidden pieces. This version's target did include the hidden pieces (it was the
  full real board after the move), but its predictor mixed the whole board into one blob of
  numbers instead of keeping each square separate, and its loss was averaged over all squares
  for only 4 moves per position, where most squares are easy. So it never directly uncovered
  what is on each hidden square. I think the predictor did learn how the board evolves after a
  move, but the scoring head still had no usable picture of where the opponent's pieces are,
  and that is key to judging whether a move is good.
- **Decision:** I will build JEPA v2, with two changes. First, everything works square by
  square: the encoder gives a latent for each of the 64 squares, the predictor uncovers the
  full real board now, including the hidden opponent pieces, and for every legal move it
  uncovers the full board after that move, all with small convolutional networks over the 8x8
  board. Second, the uncovering loss is applied directly to the squares that are hidden in the
  fogged view, for the board now and after each stored candidate move. The scoring head scores
  each uncovered board after a move, and the agent plays the best. I will compare three arms of
  the same network: the JEPA uncovering loss, no extra loss, and a loss that names each hidden
  square's real piece directly, to tell whether a gain comes from the JEPA method or from
  uncovering the board at all.
- **AI help:** Claude wrote the code and commands from my design, drafted the setup and result
  lines, refined the wording of my hypothesis, interpretation and decision.
## Nov 29: JEPA v2 hypothesis (written before training)

**What changes from v1.** v1 only predicted a latent after each move and never directly tried to
see the hidden pieces. In v2 the model first uncovers the whole board from what I can see: a guess
of every square, including the opponent's hidden pieces. Then, for each of my legal moves, the
predictor uncovers the whole board after that move. The scoring head scores each of those uncovered
boards and I play the best one. The predictor does not guess the opponent's reply; it shows the
board right after my move. The uncover loss is only on squares hidden from me, both for the board
now and for the board after the 4 stored candidate moves.

**Setup.** 397,590 params. Three arms with the same seed, data (323,310 positions from 16K games)
and 8 epochs; the only difference is the uncover loss:
- `jepa`: match the target encoder's 16-number summary of each real hidden square (EMA target
  encoder, no gradient).
- `pieces`: name the real piece on each hidden square (13 options).
- `none`: no uncover loss (control).
Each arm is rated against the 3 bots, 300 games each.

**Prediction.** The `jepa` arm beats both `none` and `pieces` by at least 50 Elo (about the size
of difference our rating intervals can show).

**Why.** `pieces` has to put its effort into exactly which piece is on each hidden square, even
when that doesn't matter for choosing a move. `jepa` predicts a learned summary of each square, so
it can keep what matters for play (for example danger, likely piece types, what a capture would
reveal) and drop details that don't. The risk to this reasoning: the board is small and exact (13
options per square), so the direct way may work just as well. (Refined with Claude: my first
version said `pieces` must commit to one answer, but its output is also a probability over the 13
options.)

**What I'll conclude.**
- `jepa` ≈ `none`: the JEPA framework doesn't add much to this fog-of-war variant. I stop JEPA
  experiments and move to the size trade-off and the write-up.
- `pieces` beats `none` but `jepa` doesn't: uncovering the board helps, but the JEPA way of
  doing it doesn't.
- `jepa` beats both by 50+ Elo: uncovering in latent space helps, and v2 becomes the candidate
  for the final entry.
- Next idea if v2 shows any gain: a two-move version (my move, then a guess of the opponent's
  reply, then score). In fog-of-war the danger of a move is often the reply, so this may be where
  a world model really helps. If v2 shows no gain, this goes in the report as future work.

## Nov 29: JEPA v2 result

- **Result:** Elo with 900 games each (300 per bot): **`none` 1341 [1313, 1367], `jepa` 1335
  [1306, 1363], `pieces` 1313 [1285, 1336]**. Scores out of 300 vs greedy / guess-sf-4x500 /
  guess-sf-16x1000: `none` 249 / 257 / 206, `jepa` 248 / 254 / 205, `pieces` 252 / 236 / 200.
  Validation match with teacher: 36.1% / 36.4% / 36.1% (v1 was 40.5%).
  Uncovering check (`jepa/probe2.py`: a linear probe on the "uncover now" map, held-out positions,
  hidden squares only). Hidden enemy pieces named correctly: last-seen reference 7.6%, `none`
  36.4%, `jepa` 48.3%, `pieces` 68.2% (its own piece head 68.3%).
- **Interpretation:** My hypothesis is not supported. `jepa` equals `none` even though it is better
  at uncovering the hidden pieces, and `pieces` uncovers best of all but is not better at playing.
  So uncovering the board doesn't really help with play here. I think the reason is the teacher:
  every arm copies Stockfish's move, and Stockfish chose it seeing the whole board. At test time
  my agent has incomplete information, so it is trying to imitate something it can't really
  imitate. Uncovering helps less than I expected because the agent doesn't learn the value of a
  move; it just tries to copy a decision made in a different kind of environment. Also, the
  direct way (`pieces`) uncovered better than JEPA, which goes against the reason in my hypothesis.
- **Decision:** My stopping rule said to stop JEPA experiments. I am deviating from it for one
  last experiment, because I now think JEPA may shine in planning with uncertain information,
  which I didn't think of earlier: guess the opponent's reply after my move, and judge the
  resulting position. This is the last experiment before choosing the final model on Dec 1.

## Nov 29: planning hypothesis (written before training)

**What changes.** Instead of imitating Stockfish (unrealistic, because Stockfish sees the whole
board and my agent doesn't), the agent judges the **value** of the position. For each legal move it
uncovers the board after my move (as in v2), imagines the board after the opponent's reply, and a
value head rates that board for me (0 lost, 1 won). The value labels are Stockfish's evaluation of
the real board after my move (which already assumes the opponent's best reply), converted to
0..1, and the reply targets are the real board after Stockfish's best reply. Trained with MSE, the
value head learns the expected value over what the fog hides. The v2 move loss stays as a policy,
and the move is chosen by policy plus value with a fixed weight set before rating.

**Arms** (same data, seed and epochs; all predict the same value label):
- `plan2-jepa`: value judged on the imagined board after the reply, with JEPA uncovering (also on
  the board after the reply).
- `plan2-none`: the same without the uncover loss. JEPA vs no JEPA, both planning.
- `plan1-jepa`: value judged right after my move, no reply step. Does imagining the reply help?
Reference: v2 `none` (1341).

**Prediction.** `plan2-jepa` is at least 50 Elo better than v2 `none`. `plan2-none` and
`plan1-jepa` are lower than `plan2-jepa`; I don't know which of those two is better.

**Why.** Learning the value of a position is something the agent can actually do with incomplete
information, unlike copying a full-information decision. And predicting the opponent's reply
lets the predictor model the opponent; I think the JEPA arm will predict the reply better than
the arm without it. The evidence against this: in v2, direct piece labels uncovered the board
better than JEPA did, so JEPA may not be the best predictor here either.

**What I'll conclude and do.**
- `plan2-jepa` ≈ `plan2-none`: JEPA doesn't help even when planning. I stop JEPA work.
- No planning arm clearly beats v2 `none` (1341): planning with a value doesn't help here either.
- Final model (Dec 1): the highest-rated agent overall; if ratings overlap, the simpler and more
  reproducible one.

## Nov 30: planning result

- **Result:** Data: 16,000 games (same positions as before) with a Stockfish value and best
  reply for each of the 4 candidates (2,000 nodes, a second engine so the teacher labels are
  unchanged). Elo with 900 games each: **`plan1-jepa` 1336 [1308, 1364], `plan2-none` 1328
  [1300, 1348], `plan2-jepa` 1305 [1286, 1331]**; reference v2 `none` 1341 [1313, 1367]. Scores
  out of 300 vs greedy / guess-sf-4x500 / guess-sf-16x1000: `plan1-jepa` 256 / 265 / 187,
  `plan2-none` 253 / 254 / 194, `plan2-jepa` 258 / 248 / 175 (v2 `none` 249 / 257 / 206).
  The value head did learn: pair accuracy (it agrees with Stockfish that the teacher move is
  better than a random candidate) 0.905 for `plan2-jepa`, 0.909 for `plan1-jepa`, but 0.825 for
  `plan2-none`, so JEPA made the value head better at ranking moves. Policy teacher match rose to
  about 41% (v2: 36%). Note: the value was trained with soft cross-entropy, not MSE as my
  hypothesis said; both learn the expected value.
- **Exploratory checks (decided after seeing the results):** the same `plan2-jepa` weights with
  only the value weight changed. Policy only (weight 0): 1344 [1316, 1372], 261 / 249 / 204.
  Value only (weight 1000): 1325 [1298, 1359], 265 / 240 / 193. So the value head can play by
  itself about as well as imitation, but no way of combining them is better.
- **Interpretation:** My hypothesis is not supported. `plan2-jepa` scored 36 below v2 `none`,
  inside the noise, and nowhere near the +50 I predicted. The agents that use the value do
  best against the weakest bot (greedy) and worst against the strongest one (guess-sf-16x1000).
  My hypothesis for why: the value head learns values from the positions it saw in training,
  which come from games between the course's bots and are often very lopsided, so it learned
  how to win against weaker play but doesn't know how to handle a stronger opponent. I have not
  tested this. It also doesn't explain why the imitation agents stop at the same level: all
  eleven agents so far, copying or judging, with or without JEPA, one or two moves ahead, land
  between 1305 and 1344 with overlapping intervals.
- **Decision:** Stop JEPA experiments (both of my stopping conditions are met). Find the best of
  the models so far and finish, since the deadline is close: re-rate the top candidates with
  more games so the intervals are tighter, then pick the final model by my rule (highest rating;
  if they still overlap, the simpler and more reproducible one).
- **AI help:** Claude refined the wording, added the numbers and the pair-accuracy and loss facts,
  and pointed out that the 36-point gap is within the noise and that value-only was not better
  against guess-sf-4x500.

## Nov 30: choosing the final model

- **Result:** I re-rated the five best candidates on fresh games (`--seed 1`, 1,000 games per
  bot, 3,000 each), because they were picked for scoring well on the seed-0 games. **`plan1-jepa`
  1339 [1324, 1354]**, `plan2-jepa` policy only 1332 [1319, 1349], v2 `none` 1319 [1304, 1336],
  v1 with JEPA off 1316 [1301, 1331], 16K baseline (entry-2) 1295 [1282, 1306]. v2 `none` dropped
  from 1341 to 1319, so part of its earlier lead was luck.
- **Decision:** The final model is `plan1-jepa`. It was near the top on both seeds and it is the
  only candidate clearly better than the baseline (about +44 Elo, intervals don't overlap). Its
  interval still overlaps with the others, so my rule (if they overlap, take the simpler and more
  reproducible one) points to v1 with JEPA off. I am choosing the top-rated model instead,
  because its gain over the baseline is real and I can test the reproduction before the
  deadline. The cost: it is trained on the Mac GPU, so the reproduction is not bit-identical and
  must be checked by retraining from a fresh clone and rating it (within 100 Elo).
- **What I conclude about JEPA:** It helped what the model learned: it uncovered more hidden
  pieces (48% vs 36%) and its value head ranked moves better (pair accuracy 0.905 vs 0.825). But
  in my controlled comparisons it did not change the Elo. So JEPA helps, but not much in chess,
  which does not need latent prediction as much as I thought. The final model's gain over the
  baseline comes from the whole design (uncovering, value planning, more labels), not from JEPA
  alone. It might do better against other students' agents than against the bots, but I have
  not tested that.
- **AI help:** Claude suggested the fresh-seed re-rating and refined the wording, and pointed
  out that the gain over the baseline can't be credited to JEPA alone.

## Nov 30: DAgger hypothesis (written before training)

**What changes.** Same model and settings as entry-3 (`plan1-jepa`); only the data changes. My
entry-3 agent played 8,000 games against `bot:guess-sf-32x4000` (rated about 1308 [1264, 1354] in a
small round robin, about 80 above the strongest bot in the old data), and every position my agent
faced was labelled by full-board Stockfish (teacher move, value and reply). My agent's own move was
played, not the teacher's, so the new data shows the positions my agent actually gets into and what
it should have done there: it learns from its own mistakes (DAgger). Training uses the old 16,000
games plus these. Two arms on this data: `plan1-jepa-dag` (as entry-3) and `plan1-none-dag` (no
JEPA loss). Both are rated like the final candidates (3,000 games, `--seed 1`).

**Prediction.** `plan1-jepa-dag` lands above entry-3's interval (above 1354; entry-3 rated 1339
[1324, 1354] and 1320 [1307, 1331] in two runs of the same command), and above `plan1-none-dag`.

**Why.** All my earlier training positions came from games between bots rated at most 1060, while
my agent is about 1330, and my agents score worst against the strongest bot. With DAgger the
training positions come from my own agent's games against a strong opponent, which are closer to
what it will face in the tournament. I think the JEPA model will use this better, because it has a
better understanding of the board than plain imitation. The evidence against this: so far JEPA
improved what the model learned (48% vs 36% of hidden pieces uncovered) but never the Elo.

**What I'll do.** Release `entry-4` only if a DAgger model's interval lies entirely above entry-3's
(lower bound above 1354), because a new entry needs a much longer reproduction (about 5 hours) and a
new audit. Otherwise entry-3 stays and this goes in the report.

## Dec 1: DAgger result and entry-4

- **Result:** The DAgger data took 3 h 33 min: 162,135 positions from 8,000 games of my entry-3
  agent against `bot:guess-sf-32x4000`. Each model trained in about 45 minutes on the old data plus
  this. Ratings, 3,000 games each (1,000 per bot):
  **`plan1-jepa-dag` 1395 [1376, 1405] (seed 1) and 1396 [1377, 1414] (seed 2); `plan1-none-dag`
  1386 [1367, 1400] and 1385 [1367, 1402]; entry-3 1330 [1316, 1344]** in the same seed-2 session.
  Scores out of 1,000 vs greedy / guess-sf-4x500 / guess-sf-16x1000: `plan1-jepa-dag` 853.5 / 862 /
  791 (seed 1) and 858 / 874 / 778 (seed 2); `plan1-none-dag` 847 / 866 / 773.5 and 842 / 883 / 759;
  entry-3 832 / 834 / 676. Validation: pair accuracy 0.922 with JEPA vs 0.884 without; policy match
  42.4% vs 42.0%.
- **Head-to-head (`jepa/match.py`):** random 4-ply openings, each played twice with colors swapped,
  no Stockfish in the games. Sanity check: an agent against itself scored exactly 0.500. My test,
  stated before running: JEPA's score above 0.500 with the whole interval above it.
  1,000 openings (seed 0): 1,021 wins, 13 draws, 966 losses, 0.514 [0.492, 0.535], +10 [-5, +24],
  not conclusive. So I ran 4,000 new openings (seed 1, number fixed before running):
  **4,093 wins, 51 draws, 3,856 losses, 0.515 [0.504, 0.526], +10 Elo [+3, +18]**. All 5,000
  openings together: 5,114 wins, 64 draws, 4,822 losses, about +10 Elo.
- **Interpretation:** DAgger works. Learning from its own games against a stronger opponent gave
  about +65 Elo over entry-3, confirmed on two independent sets of games, and the gain is mostly
  against the strongest bot (676 to about 780 out of 1,000), which is exactly the weakness I
  explained before: all my earlier training positions came from games between weak bots. Both parts
  of my hypothesis are supported. JEPA beats the same model without JEPA: the head-to-head on 4,000
  new openings puts the whole interval above zero, and every test points the same way by the same
  amount (+9 and +11 against the bots, +10 and +10 head-to-head). The edge is small (about +10 Elo),
  and JEPA also ranks moves better (pair accuracy 0.922 vs 0.884). So with data from its own games,
  JEPA does help play, not only the representation.
- **Decision:** Release `entry-4` = `plan1-jepa-dag`. My rule is met: its lower bound (1376 and
  1377) is above entry-3's upper bound (1354), and above entry-3's same-session interval (1344).
  Before release: a fresh-clone run of the full reproduce.sh (about 5.5 hours) and the audit.
  Future work, not now because of the deadline: `plan2-jepa` with DAgger, since plan1 does not model
  the opponent's reply and JEPA helps here; more DAgger rounds.
- **AI help:** Wording and analysis were AI-assisted; the ideas and decisions are mine.

## Dec 1: does JEPA's edge grow with model size and data? (written before training)

- **Plan:** Use the free parameter budget. 96 channels instead of 64 gives 806,466 parameters,
  still under 1M, so the size bonus is unchanged. First, on the same data as entry-4 (485,445
  positions), train `plan1-jepa-dag-c96` and `plan1-none-dag-c96`. Later, after a second DAgger
  round (half self-play from random openings, half a mix of stronger guess-sf bots), train JEPA and
  no-JEPA again on all the data at the better width. Each JEPA vs no-JEPA pair is compared
  head-to-head on 4,000 random openings, like the +10 [+3, +18] result at 64 channels.
- **Prediction:** The 96-channel models are better than the 64-channel ones, and JEPA scales better
  than no-JEPA: its edge grows with model size and with data. Each edge is measured to about +-8
  Elo, so I will only call it a real increase if an edge reaches about +25 Elo or more (well above
  the +10 at 64 channels); a smaller increase is within the noise.
- **Why:** JEPA's loss teaches the model to uncover the hidden board on top of copying moves. A
  bigger model has room to learn both, and more data from real games gives the uncovering more to
  learn from, so I expect the gap to grow.
- **AI help:** Wording and analysis were AI-assisted; the ideas and decisions are mine.

## Dec 1: size result (64 vs 96 channels)

- **Result:** Same data as entry-4 (485,445 positions), 96 channels (806,466 parameters, still under 1M).
  Ratings, 3,000 games, `--seed 2`: **`plan1-jepa-dag-c96` 1421 [1404, 1439]**, `plan1-none-dag-c96`
  1399 [1378, 1418]; at 64 channels with the same seed, `plan1-jepa-dag` (entry-4) 1396 [1377, 1414] and
  `plan1-none-dag` 1385 [1367, 1402]. Validation: policy match 42.3% / 42.1%, pair accuracy 0.911 / 0.917.
  Head-to-head (`jepa/match.py`): **96-channel JEPA vs entry-4: +14 Elo [+4, +24]** (2,000 openings,
  seed 2; 2,074 wins, 14 draws, 1,912 losses). **96-channel JEPA vs 96-channel no-JEPA: +14 Elo [+7, +21]**
  (4,000 openings, seed 3; 4,137 wins, 46 draws, 3,817 losses), compared with +10 [+3, +18] at 64 channels.
- **Interpretation:** The bigger model is better: +14 head-to-head against entry-4 and +25 against the
  bots, at no cost to the size bonus. JEPA keeps its edge at the bigger size (+14, the whole interval
  above zero), so it is now confirmed at two model sizes. The edge went from +10 to +14, but my threshold
  for calling it a real increase was +25, so I can't claim that JEPA's edge grows with size; it holds.
- **Decision:** Use 96 channels from now on. The 96-channel JEPA agent plays the second DAgger round,
  and it is the backup candidate for entry-5.
- **AI help:** Wording and analysis were AI-assisted; the ideas and decisions are mine.

## Dec 1: second DAgger round (written before training)

- **Plan:** The 96-channel JEPA agent (the strongest so far) plays 10,000 more games with 4 random opening
  moves each: half against itself (both sides' positions kept) and half against a mix of stronger
  Stockfish bots that play under fog (`guess-sf-16x1000`, `32x4000`, `64x2000`, `8x16000`), with the same
  full-board labels (seed 2). Then I train JEPA and no-JEPA at 96 channels on all the data (about 755K
  positions) and compare them like before.
- **Prediction:** The round-2 JEPA model beats both entry-4 and the round-1 96-channel model, and JEPA's
  edge over no-JEPA grows with the extra data (a real increase only if it reaches about +25 Elo, as I set
  before).
- **Rule for entry-5:** release a new entry only if it beats entry-4 head-to-head with the whole interval
  above zero and is not lower than entry-4 against the bots. If round 2 does not beat the round-1
  96-channel model, that model is the entry-5 candidate instead.
- **AI help:** Wording and analysis were AI-assisted; the ideas and decisions are mine.

## Dec 2: second DAgger round result and entry-5

- **Result:** Round-2 data: 270,846 positions from 10,000 games of the 96-channel JEPA agent (half
  self-play, half the mix of stronger bots, 4 random opening moves). Trained at 96 channels on all
  data (756,291 positions). Bot ratings, 3,000 games, `--seed 2`: **`plan1-jepa-r2` 1441 [1422, 1459]**,
  `plan1-none-r2` 1410 [1395, 1428] (entry-4 1396, round-1 96-channel JEPA 1421 with the same seed).
  Scores out of 1,000 vs greedy / guess-sf-4x500 / guess-sf-16x1000: JEPA 892 / 901 / 810, no-JEPA
  878 / 875 / 787. Head-to-head (`jepa/match.py`): **vs entry-4 +98 Elo [+87, +108]** (2,000 openings,
  2,542 wins, 13 draws, 1,445 losses); vs round-1 96-channel JEPA +70 [+59, +81]; **JEPA vs no-JEPA
  +20 [+13, +27]** (4,000 openings). Validation: policy match 41.8% / 41.4%; pair accuracy **0.909 with
  JEPA vs 0.694 without**.
- **Interpretation:** The second round helped a lot again: +45 against the bots and +98 head-to-head
  over entry-4. The head-to-head gain is about twice the bot gain, probably because self-play teaches
  the agent to beat agents that play like itself; my tournament opponents are also neural agents, but
  the bot number is the safer estimate. JEPA's edge over no-JEPA has grown at every step: +10 (64
  channels), +14 (96 channels), +20 (96 channels with round-2 data). That is still below the +25 I set
  as proof of growth, so I call it a consistent upward trend, not a proven one. Without JEPA, the value
  head's ranking of moves dropped badly on the new data (0.694 vs 0.909), so the JEPA loss seems to keep
  the value head stable when the data changes. My prediction is supported for beating entry-4 and the
  round-1 model; for JEPA's edge growing, the trend points that way but does not reach my bar.
- **Decision:** entry-5 = `plan1-jepa-r2`, per my rule (beats entry-4 head-to-head with the whole
  interval above zero, and higher against the bots). No more experiments before the deadline: the
  reproduction chain is now about 10.5 hours and must run alone.
- **AI help:** Wording and analysis were AI-assisted; the ideas and decisions are mine.

## Dec 2: why did the no-JEPA value head fail on round-2 data? (written before testing)

- **Observation:** the round-2 no-JEPA model ranked moves badly from its first epoch (pair accuracy
  0.64 to 0.72 for all 8 epochs, 0.694 at the end), while the same architecture on round-1 data
  reached 0.917 and round-2 JEPA reached 0.909. All models are trained from scratch on all their
  data mixed together, so this is not catastrophic forgetting.
- **Hypothesis:** without JEPA, nothing directly trains the "board after my move" network to show
  what a move does, so on the harder round-2 data its value became move-blind: it judges the
  position but barely separates the candidate moves. With JEPA, that network is trained to predict
  the real board after each move, so the value stays move-aware.
- **Test (`jepa/value_spread.py`, on fresh positions no model trained on):** I expect round-2 no-JEPA
  to show a much smaller after-move change and value spread across the candidate moves than round-2
  JEPA, with round-1 no-JEPA in between or fine. If the after-move change is similar for both, the
  hypothesis is wrong.
- **AI help:** Wording and analysis were AI-assisted; the ideas and decisions are mine.

## Hypothesis: plan2 + DAgger (Dec 2, future work)
Plan2 (opponent reply) didn't beat plan1 before DAgger. I think that's because it never trained on positions where its own plans went wrong. With round-2 DAgger data, the reply tower would see the opponent's best answers to the agent's own moves, so plan2 + DAgger should beat plan1 + DAgger head-to-head. Not tested in the class project (stopped at entry-5); left as future work.

AI-assisted wording; the idea is mine.

## Result: is the value head move-aware? (Dec 2)
- **Data:** 11,296 fresh positions (seed 99, no model trained on them), each with 4 different valid candidates.
- **After-move change** (how much the imagined board differs between candidate moves): JEPA r2 0.069, no-JEPA r2 0.003; JEPA r1 0.070, no-JEPA r1 0.007.
- **Value spread across candidates** (true 0.087): JEPA r2 0.059, no-JEPA r2 0.000; JEPA r1 0.054, no-JEPA r1 0.002.
- **Pair accuracy:** JEPA r2 0.897, no-JEPA r2 0.694; JEPA r1 0.874, no-JEPA r1 0.884.
- **Verdict:** the main prediction holds. Without JEPA the after-move network is move-blind, 10 to 23 times less change than with JEPA, so the value head adds almost nothing to move choice (5 x 0.002 is about 0.01) and the agent plays by policy alone. With JEPA the lookahead actually works. Part of my prediction was wrong: round-1 no-JEPA was not fine, it was already move-blind and only kept a faint ordering, which round 2 then lost.
- **Caveats:** one training seed per model; test positions come from games by the round-1 JEPA agent.
- **AI help:** Wording and analysis were AI-assisted; the ideas and decisions are mine.

## Result: why it wins and loses, from game records (Dec 3)
- **Setup:** 1,000 official games each against bot:guess-sf-16x1000 (seed 7, same openings) for entry-5 and no-JEPA r2, analyzed with jepa/analyze_games.py.
- **Results:** entry-5 82.2% wins, rating 1491 [1463, 1520]; no-JEPA r2 83.3%, 1504 [1480, 1536]. Same strength against this bot.
- **Losses:** 177 for entry-5, all to an attacker the agent could not see: 50% king already attacked by a hidden piece, 46% king moved into a hidden attack, 4% last move exposed the king. Attackers mostly long-range: queen 58, rook 56, bishop 29. No-JEPA: the same pattern (1 of 167 losses to a visible attacker).
- **Missed wins:** 0 in 18,413 entry-5 moves. When the enemy king is capturable, it always takes it.
- **Verdict:** the agent is tactically clean on what it can see; it loses to hidden long-range threats. JEPA does not reduce those losses against this bot, so its edge (+20 head-to-head) is not from avoiding hidden attackers. My guess, not tested: against this bot hidden threats decide games and neither model infers them, while against similar agents the working lookahead matters more. Better inference of hidden attackers is the clearest next step.
- **AI help:** Wording and analysis were AI-assisted; the ideas and decisions are mine.
