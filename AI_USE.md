# AI assistance disclosure

| Tool | What I used it for | Roughly how much | Where |
|---|---|---|---|
| Claude (Anthropic) | Explaining the course rules, the baseline code and the research papers (JEPA, V-JEPA 2-AC); giving the setup, training and evaluation commands step by step | Every session (Nov 15 to Dec 4) | All commits from 1ea4d67 on |
| Claude (Anthropic) | Writing the code for my designs: the data generator extensions (full boards, planning labels, DAgger mode), the JEPA v1, v2 and planning models, agents and training scripts, the uncovering probe, and all their tests | All model and training code after the baseline | `jepa/`, `agents/jepa/`, `agents/jepa2/`, `agents/plan/`, `submission/` (plan1-jepa), `tests/` |
| Claude (Anthropic) | Suggestions I accepted: the data-size experiment; the three-arm controls; the linear probe to check uncovering; using a Stockfish value instead of imitation for the planning version; DAgger as the concrete form of my idea to train against stronger opponents; re-rating the top candidates on fresh games; separating the planning labels from the teacher's Stockfish so the labels stay identical | About ten design choices | JOURNAL.md (each entry's AI help line says what) |
| Claude (Anthropic) | Refining the wording of my drafts, and pointing out claims my evidence did not support | One pass each | PLAN.md, JOURNAL.md |
| Claude (Anthropic) | Drafting the documentation from my measured numbers | One pass each | submission/MODEL.md, reproduce.sh, REPRODUCE.md, SELF_CHECK_REPORT.md |

My own ideas and decisions: using JEPA to uncover the hidden board (including the opponent's
pieces); the two-move version that guesses the opponent's reply; training against stronger
opponents; every hypothesis and prediction in the journal; when to stop experimenting; and the
choice of the final model. I reviewed and ran all the code on my own machine. Commits coauthored
by an agent carry the trailer `Co-Authored-By: Claude`.


## Final report (Dec 12)
Claude drafted report.pdf from my journal and results, in my voice, and made the figures. I reviewed and approved the content, and checked the results and claims against my journal.
