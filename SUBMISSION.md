# HW7 submission — Blackjack

## AI-use declaration

I used **Google Gemini** as a coding and study assistant for the following tasks:
- Structuring and verifying the state/action counting formulas for Part A and double-checking manual arithmetic for Part B before writing any code.
- Assisting with writing and structuring the Python scripts for Part C (`part_c_paper_replay.py`) and Part D (`part_d_fixed_policy.py`, `part_d_qlearning.py`), including CSV logging, checkpoint saving, and Matplotlib visualizations.
- 

All handwritten calculations in `paper/` were completed and committed before implementing the learning scripts, and all code was executed and verified locally in PyCharm.

## Setup and reproduction

### Environment and dependency versions
- **Python:** `3.14.0`
- **Gymnasium:** `1.4.0` (environment: `Blackjack-v1`, `natural=False`, `sab=False`)
- **NumPy:** `2.5.5`
- **Matplotlib:** `3.11.2`

### Installation
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install gymnasium==1.4.0 numpy==2.5.5 matplotlib==3.11.2
```

### Exact reproduction commands
1. **Part C — Fixed-history paper replay** (reads `data/states.csv` and `data/paper-games.csv`, writes to `outputs/paper-replay/`):
   ```bash
   python part_c_paper_replay.py
   ```
2. **Part D (1/2) — Fixed-policy collection and evaluation** (collects 10,000 games per seed `11, 22, 33`, runs Model-based, Monte Carlo, and TD(0) on the shared logs, writes to `outputs/part-d/`):
   ```bash
   python part_d_fixed_policy.py
   ```
3. **Part D (2/2) — Q-learning training (`epsilon=0.2` and `epsilon=0.0`) and frozen-policy evaluation** (trains 50,000 games per seed `11, 22, 33`, evaluates frozen tables and fixed baseline for 10,000 games on paired seeds `1011, 1022, 1033`, writes tables and plots to `outputs/part-d/`):
   ```bash
   python part_d_qlearning.py
   ```

---

## Part A — Count states and actions

**Original handwritten Part A work:** see scans/photos in [`paper/`](paper/) (committed prior to any code implementation).

### Blackjack MDP formulation (in my own words)
- **States (observations):** A 3-tuple `(player_sum, dealer_showing, usable_ace)`, where `player_sum` is the player's hand total, `dealer_showing` is the dealer's single face-up card (`1` for Ace, `2–10` for 2–10/face cards), and `usable_ace` is a boolean flag indicating whether the player holds an Ace currently counted as 11. `END` is a terminal marker with zero continuation value.
- **Actions:** `0 = stick` (end the player's turn and let the dealer draw until reaching at least 17) and `1 = hit` (draw one card with replacement).
- **Rewards & discount:** `+1` for a win, `-1` for a loss (including busting), and `0` for a draw or any nonterminal `hit`. With `natural=False, sab=False`, there is no bonus for a natural blackjack. Discount factor is $\gamma = 1.0$ because only the final outcome matters.
- **Termination:** The episode terminates immediately when the player busts (`player_sum > 21`) after hitting, or after the player sticks and the dealer completes their hand.
- **Why `usable_ace` must be part of the state:** Two hands with the same numerical sum have completely different transition dynamics under `hit`. For example, hard 17 (`(17, d, False)`) busts immediately on any card 5–10, whereas soft 17 (`(17, d, True)`, e.g., Ace + 6) cannot bust on the next hit because the Ace converts from 11 to 1 (e.g., drawing a 10 yields hard 17). Without `usable_ace`, the environment would not satisfy the Markov property.

### Summary formulas, assumptions, and examples
- **Blackjack (restricted decision obs `12–21`, dealer `1–10`, `usable_ace` yes/no):**
  $10 \times 10 \times 2 = 200$ observations (**exact** for restricted representation; **part of the full state space** since sums `< 12`, `END`/busts, exact card compositions, and the dealer's hidden hole card are excluded). With 2 action labels (`stick`, `hit`), the restricted Q-table has $200 \times 2 = 400$ entries. Two underlying card situations with the same observation `(18, 6, False)` are player `10+8` vs dealer `6` + hidden `10`, and player `9+9` vs dealer `6` + hidden `4`. Exposing the dealer's hole card would leak privileged simulator state and produce an illegal policy under real rules.
- **Durak (2-player, 36-card 6–A, non-transfer, elementary moves):**
  Unordered 6-card initial hand: $\binom{36}{6} = 1{,}947{,}792$ (order ignored because a hand is a set; **part of full state**). Given 6 own cards and 1 exposed trump card outside the hand, 29 unknown cards remain, leaving $\binom{29}{6} = 475{,}020$ candidate opponent hands (**part of hidden state**, because the remaining 23 stock cards also have $23!$ orderings that affect future draws). Action labels: 38 elementary actions (play each of 36 cards, pick up, end attack). Legal opening actions on an empty table with 6 distinct cards: **6**. Concrete defense (trumps ♥, attack `10♣`, hand `6♣, 9♣, A♣, 7♥, Q♥, 8♠`): legal actions are `{play A♣, play 7♥, play Q♥, pick up}` → **4**. Full simulator state includes both hands, table pairs, trump card/suit, ordered stock, discard pile, phase, and turn; the player observes only own hand, visible table, trump, hand/stock sizes, seen discards, phase, and turn.
- **Tic-tac-toe (3×3, X first, alternating, stop at win/full):**
  Raw board encodings: $3^9 = 19{,}683$ (**exact** for encodings; **upper bound** on legally reachable states because it includes impossible piece-count imbalances and post-terminal boards where both players win or play continued after a win). Action labels: **9** squares `(row, col)`. In the given position (`X O X / . O . / . . .`), `#X = 2` and `#O = 2`, so it is **X's turn** with **5** legal placements: `(1,0), (1,2), (2,0), (2,1), (2,2)`. Legal board contents uniquely determine whose turn it is, so multiplying all encodings by 2 does not count legal states.
- **Small Nim `(2, 3, 4)` (labeled piles, last stone wins):**
  Pile configurations within limits: $(2+1)(3+1)(4+1) = 60$ (**exact** for pile configurations). Including 2 players to move: $60 \times 2 = 120$ (**exact** for encodings; **upper bound** on reachable states, since e.g. `(2,3,4)` with Player 2 to move is unreachable from Player 1's opening turn, and `(0,0,0)` is terminal). Action labels `(pile, k)`: $2+3+4 = 9$. Legal actions: **9** at `(2,3,4)`, **3** at `(0,1,2)` (`(2,1), (3,1), (3,2)`), and **0** at `(0,0,0)`. "Choose a pile" is incomplete because removing different stone counts yields different successor states. Treating piles as unlabeled merges permutations and collapses the 60 labeled configurations to **28** unordered multisets.

### Comparison table

| Game | Representation | State-count formula | Type of count | Action representation | Legal-action count in example | Hidden information |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Blackjack** | Restricted decision obs `(sum 12–21, dealer 1–10, usable_ace)` | $10 \times 10 \times 2 = 200$ (Q-table: $200 \times 2 = 400$) | Exact for restricted obs; part of full state space | 2 labels (`0=stick`, `1=hit`) | 2 (any nonterminal state) | Yes: dealer's hidden hole card & exact cards |
| **Durak** (2p, 36-card, non-transfer) | Single hand / candidate opponent hand | $\binom{36}{6}=1{,}947{,}792$; $\binom{29}{6}=475{,}020$ | Exact for hand components; part of full state space | 38 elementary labels (36 single-card plays, pick up, end attack) | 6 (empty-table opening); **4** (defense vs `10♣`) | Yes: opponent hand & ordered remaining stock |
| **Tic-tac-toe** | 3×3 board encoding `(empty, X, O)` | $3^9 = 19{,}683$ | Exact for encodings; upper bound on reachable states | 9 square labels `(row, col)` | **5** (X to move) | No (perfect information) |
| **Nim `(2,3,4)`** | Labeled piles + player to move | $(2+1)(3+1)(4+1)=60$; with turn: $60 \times 2 = 120$ | Exact for encodings; upper bound on reachable states | 9 labels `(pile, stones_removed)` | **9** at `(2,3,4)`; **3** at `(0,1,2)`; **0** at `(0,0,0)` | No (perfect information) |

- **Which games need an especially large Q-table?** **Durak** would require an intractably huge Q-table due to millions of hand combinations, table pairs, trump/discard history, hidden information, and 38 action labels. Tic-tac-toe is moderate (thousands of reachable states $\times 9$ actions), while restricted Blackjack (400 entries) and small Nim ($\le 120 \times 9 = 1{,}080$ entries) are easily stored in small tables.
- **Why action labels need not equal legal actions now:** Action labels enumerate all moves that could ever exist anywhere in the game, whereas legal actions in a given position are constrained by the current state rules (empty squares in Tic-tac-toe, remaining stones in Nim, valid beating cards or pick-up in Durak, and 0 actions in any terminal state).

---

## Part B — Paper calculations

**Original handwritten Part B calculations (all four methods):** see scans/photos in [`paper/`](paper/).

The original paper work for Parts A and B was completed and committed to Git (`Add original paper work for Parts A and B`) **before** implementing any learning code in Parts C and D. All 45 tracked values across Model-based learning (sweeps $V_1, V_2$), Every-Visit Monte Carlo (1 pass), TD(0) (2 passes), and Q-learning (2 passes) matched the code output exactly (max difference $2.78 \times 10^{-17}$ from IEEE-754 floating-point arithmetic), so no corrections to the original paper sheets were required.

---

## Part C — Reproduce the calculations

**Fixed-history replay script:** [`part_c_paper_replay.py`](part_c_paper_replay.py)
**Saved outputs:**
- Full console report (counts, $\hat{T}$, $\hat{R}$, $V_1/V_2$, MC returns/counts/averages, every TD(0) and Q-learning update, final tables): [`outputs/paper-replay/replay_report.txt`](outputs/paper-replay/replay_report.txt)
- Comparison table (CSV & Markdown): [`outputs/paper-replay/comparison_table.csv`](outputs/paper-replay/comparison_table.csv), [`outputs/paper-replay/comparison_table.md`](outputs/paper-replay/comparison_table.md)
- Machine-readable final tables: [`outputs/paper-replay/final_tables.json`](outputs/paper-replay/final_tables.json)

| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Model-based | A | Sweep 1 (V1) | -0.333333 | -0.333333 | +0.00e+00 | Exact match (within float precision) |
| Model-based | B | Sweep 1 (V1) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Model-based | C | Sweep 1 (V1) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Model-based | D | Sweep 1 (V1) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Model-based | E | Sweep 1 (V1) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Model-based | A | Sweep 2 (V2) | -0.333333 | -0.333333 | +0.00e+00 | Exact match (within float precision) |
| Model-based | B | Sweep 2 (V2) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Model-based | C | Sweep 2 (V2) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Model-based | D | Sweep 2 (V2) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Model-based | E | Sweep 2 (V2) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Monte Carlo | A | Pass 1 (Final) | -0.333333 | -0.333333 | +0.00e+00 | Exact match (within float precision) |
| Monte Carlo | B | Pass 1 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Monte Carlo | C | Pass 1 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Monte Carlo | D | Pass 1 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Monte Carlo | E | Pass 1 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| TD(0) | A | After Pass 1 | -0.080000 | -0.080000 | +0.00e+00 | Exact match (within float precision) |
| TD(0) | B | After Pass 1 | -0.010000 | -0.010000 | -8.67e-18 | Exact match (within float precision) |
| TD(0) | C | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| TD(0) | D | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| TD(0) | E | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| TD(0) | A | After Pass 2 (Final) | -0.140030 | -0.140030 | -2.78e-17 | Exact match (within float precision) |
| TD(0) | B | After Pass 2 (Final) | -0.018100 | -0.018100 | -3.47e-18 | Exact match (within float precision) |
| TD(0) | C | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| TD(0) | D | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| TD(0) | E | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (A, stick) | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (A, hit) | After Pass 1 | -0.080000 | -0.080000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (B, stick) | After Pass 1 | -0.010000 | -0.010000 | -8.67e-18 | Exact match (within float precision) |
| Q-learning | (B, hit) | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (C, stick) | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (C, hit) | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (D, stick) | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (D, hit) | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (E, stick) | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (E, hit) | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (A, stick) | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (A, hit) | After Pass 2 (Final) | -0.139220 | -0.139220 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (B, stick) | After Pass 2 (Final) | -0.018100 | -0.018100 | -3.47e-18 | Exact match (within float precision) |
| Q-learning | (B, hit) | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (C, stick) | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (C, hit) | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (D, stick) | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (D, hit) | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (E, stick) | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (E, hit) | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |

**Why the four Part B methods disagree after limited replay:** Model-based learning and Monte Carlo compute exact sample averages over the 4 games immediately (`V(A) = -1/3`, `V(B) = 0`), whereas TD(0) and Q-learning apply small incremental updates ($\alpha = 0.1$) from zero, leaving them unconverged after 2 passes and sensitive to transition order (Game 4's `-1` at B pulls $V(B)$ to `-0.0181`). Moreover, Q-learning bootstraps via $\max_{a'} Q(s', a')$ over both actions including untried 0-initialized actions: in Pass 2 Game 1 Step 1, `A -> B` bootstraps $\max(-0.01, 0) = 0$ instead of `-0.01`, causing $Q(A, \text{hit}) = -0.13922$ to differ from TD(0)'s $V(A) = -0.14003$.

---

## Part D — Simulated games

### Fixed-policy value estimates

**Script:** [`part_d_fixed_policy.py`](part_d_fixed_policy.py)
**Shared transition logs (10,000 games per seed, hit below 20 / stick at 20–21):**
- [`outputs/part-d/fixed_policy_logs/seed_11_games.csv`](outputs/part-d/fixed_policy_logs/seed_11_games.csv) (17,958 transitions, 0 cut-offs, mean reward `-0.3424`)
- [`outputs/part-d/fixed_policy_logs/seed_22_games.csv`](outputs/part-d/fixed_policy_logs/seed_22_games.csv) (18,036 transitions, 0 cut-offs, mean reward `-0.3507`)
- [`outputs/part-d/fixed_policy_logs/seed_33_games.csv`](outputs/part-d/fixed_policy_logs/seed_33_games.csv) (17,912 transitions, 0 cut-offs, mean reward `-0.3585`)

**Checkpoint value tables, visit counts, and summaries (checkpoints 100, 1,000, and 10,000, split into `_no_ace.csv` and `_usable_ace.csv`):**
- Summary report: [`outputs/part-d/fixed_policy_eval/fixed_policy_summary.txt`](outputs/part-d/fixed_policy_eval/fixed_policy_summary.txt)
- Frequent vs. rare state comparison CSV: [`outputs/part-d/fixed_policy_eval/selected_states_comparison.csv`](outputs/part-d/fixed_policy_eval/selected_states_comparison.csv)
- Per-seed checkpoint tables: [`outputs/part-d/fixed_policy_eval/seed_11/`](outputs/part-d/fixed_policy_eval/seed_11/), [`seed_22/`](outputs/part-d/fixed_policy_eval/seed_22/), [`seed_33/`](outputs/part-d/fixed_policy_eval/seed_33/)
- Heatmap visualization (Seed 11, 10,000 games): [`outputs/part-d/plots/fixed_policy_values_seed11.png`](outputs/part-d/plots/fixed_policy_values_seed11.png)

![Fixed-policy state values at 10,000 games (Seed 11)](outputs/part-d/plots/fixed_policy_values_seed11.png)

#### Coverage, missing states, and model-based convergence
Across the full 280 reachable decision-state grid (`180` no-usable-ace sums `4–21` $\times 10$ dealer cards + `100` usable-ace sums `12–21` $\times 10$ dealer cards):
- At **100 games**, `162–184` states are still missing (`UNOBSERVED`), mostly rare low sums (`4–6`) and soft hands (`usable_ace = 1`).
- At **1,000 games**, `33–37` rare states remain `UNOBSERVED`.
- At **10,000 games**, all **280/280** states are observed (`missing = 0`) across all three seeds.

Unobserved states are explicitly written as `UNOBSERVED` rather than reported as `0.0`. Synchronous model-based policy evaluation converged cleanly (`tol = 1e-6`, max `10,000` sweeps) in **5–12 sweeps** at every checkpoint across all seeds. Because every logged episode ran to a terminal `END` transition (0 cut-offs), every nonterminal successor `s'` reached during a completed episode also had its own outgoing transition under $\pi(s')$ recorded in the same episode; consequently, `missing_successor_affected = 0` at all checkpoints.

#### Comparison of frequent vs. rare states (Seed 11)

| State | Checkpoint | Visits | Model-Based | Monte Carlo | TD(0) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Frequent: `(20, 10, no ace)` | 100 / 1,000 / 10,000 | 6 / 60 / 606 | +0.3333 / +0.4667 / +0.4158 | +0.3333 / +0.4667 / +0.4158 | +0.1729 / +0.5111 / +0.4393 |
| Frequent: `(16, 10, no ace)` | 100 / 1,000 / 10,000 | 3 / 32 / 412 | -0.7259 / -0.7721 / -0.6341 | -0.3333 / -0.7812 / -0.6456 | -0.1920 / -0.6858 / -0.7057 |
| Frequent: `(18, 6, no ace)` | 100 / 1,000 / 10,000 | 1 / 11 / 116 | +0.0000 / -0.7203 / -0.7578 | +0.0000 / -0.7273 / -0.7586 | +0.0000 / -0.6035 / -0.8351 |
| Moderate/Soft: `(18, 10, usable ace)` | 100 / 1,000 / 10,000 | 1 / 5 / 51 | -0.4830 / -0.5867 / -0.5237 | -1.0000 / -0.8000 / -0.5882 | +0.0000 / -0.1521 / -0.3362 |
| Rare/Soft: `(12, 6, usable ace)` | 100 / 1,000 / 10,000 | 0 / 1 / 5 | UNOBS / -0.6494 / -0.4845 | UNOBS / -1.0000 / -1.0000 | UNOBS / -0.0249 / -0.1306 |
| Rare/Low: `(4, 10, no ace)` | 100 / 1,000 / 10,000 | 0 / 2 / 13 | UNOBS / -0.4686 / -0.5244 | UNOBS / -1.0000 / -0.5385 | UNOBS / -0.0485 / -0.3406 |

- **Why methods differ and converge with more games:**
  - At terminal-stick states like `(20, 10, no ace)`, Model-based and Monte Carlo are **identical** (`+0.4158` at 10,000 games) because there is only one transition `(s, stick) -> END`, so the empirical mean reward equals the sample return average. TD(0) fluctuates around them (`+0.4393`) because constant $\alpha = 0.1$ weights recent episodes exponentially more than earlier ones.
  - At nonterminal states like `(16, 10, no ace)` and especially rare states like `(12, 6, usable ace)` (only 5 visits in 10,000 games), **Monte Carlo** suffers high variance (`-1.0000` from 5 unlucky returns), **Model-based** pools transition structure from better-visited successor states (`-0.4845`, much lower variance), and **TD(0)** lags near its zero initialization (`-0.1306`) because 5 updates with $\alpha = 0.1$ move an estimate less than halfway toward the true value. As games grow from 100 → 1,000 → 10,000, all three methods become much more consistent on frequently visited states.

---

### Q-learning and baseline evaluation

**Script:** [`part_d_qlearning.py`](part_d_qlearning.py)
**Summary report & CSV:** [`outputs/part-d/q_learning/q_learning_summary.txt`](outputs/part-d/q_learning/q_learning_summary.txt), [`outputs/part-d/q_learning/evaluation_summary.csv`](outputs/part-d/q_learning/evaluation_summary.csv)

Frozen evaluation over **10,000 new games** per seed (greedy action selection, no exploration, no Q-table updates, 100-action safety limit):

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 11 | Fixed baseline (hit < 20) | 1011 | 2962 | 6462 | 576 | 0 | -0.3500 |
| 11 | Q-learning (eps=0.2) | 1011 | 4204 | 4894 | 902 | 0 | -0.0690 |
| 11 | Q-learning (eps=0.0) | 1011 | 4102 | 4900 | 998 | 0 | -0.0798 |
| 22 | Fixed baseline (hit < 20) | 1022 | 2935 | 6481 | 584 | 0 | -0.3546 |
| 22 | Q-learning (eps=0.2) | 1022 | 4209 | 4847 | 944 | 0 | -0.0638 |
| 22 | Q-learning (eps=0.0) | 1022 | 4161 | 4909 | 930 | 0 | -0.0748 |
| 33 | Fixed baseline (hit < 20) | 1033 | 2950 | 6496 | 554 | 0 | -0.3546 |
| 33 | Q-learning (eps=0.2) | 1033 | 4178 | 4941 | 881 | 0 | -0.0763 |
| 33 | Q-learning (eps=0.0) | 1033 | 4227 | 4877 | 896 | 0 | -0.0650 |

**3-seed averages (frozen evaluation):**
- **Fixed baseline (`hit < 20`):** mean = **`-0.3531`** ($\text{std} = 0.0022$)
- **Q-learning (`eps = 0.2`):** mean = **`-0.0697`** ($\text{std} = 0.0051$, gain = **`+0.2834`** over baseline)
- **Q-learning (`eps = 0.0`):** mean = **`-0.0732`** ($\text{std} = 0.0061$, gain = **`+0.2799`** over baseline)

**Cut-offs:** `0` cut-offs occurred across all fixed-policy logs (30,000 games), all Q-learning training runs (300,000 games), and all frozen evaluations (90,000 games). No games had to be excluded.

---

### Plots and learned policies

- **Training curves (1,000-game blocks, solid) vs. frozen greedy evaluation (dashed):**
  [`outputs/part-d/plots/training_curves_eps02_vs_eps00.png`](outputs/part-d/plots/training_curves_eps02_vs_eps00.png)
  [`outputs/part-d/q_learning/training_blocks.csv`](outputs/part-d/q_learning/training_blocks.csv)
- **Learned greedy hit/stick policies (separated by usable ace vs. no usable ace, all 3 seeds):**
  - `epsilon = 0.2`: [`outputs/part-d/plots/learned_policies_eps02.png`](outputs/part-d/plots/learned_policies_eps02.png)
  - `epsilon = 0.0`: [`outputs/part-d/plots/learned_policies_eps00.png`](outputs/part-d/plots/learned_policies_eps00.png)
- **Q-tables, hit/stick policy CSVs, and state-action visit counts** (each folder contains `q_stick_no_ace.csv`, `q_hit_no_ace.csv`, `q_stick_usable_ace.csv`, `q_hit_usable_ace.csv`, `counts_*`, and `policy_*`):
  - `eps = 0.2`: [`eps_0.2_seed_11/`](outputs/part-d/q_learning/eps_0.2_seed_11/), [`eps_0.2_seed_22/`](outputs/part-d/q_learning/eps_0.2_seed_22/), [`eps_0.2_seed_33/`](outputs/part-d/q_learning/eps_0.2_seed_33/)
  - `eps = 0.0`: [`eps_0.0_seed_11/`](outputs/part-d/q_learning/eps_0.0_seed_11/), [`eps_0.0_seed_22/`](outputs/part-d/q_learning/eps_0.0_seed_22/), [`eps_0.0_seed_33/`](outputs/part-d/q_learning/eps_0.0_seed_33/)

![Training curves vs frozen evaluation](outputs/part-d/plots/training_curves_eps02_vs_eps00.png)

![Learned policies epsilon=0.2](outputs/part-d/plots/learned_policies_eps02.png)

![Learned policies epsilon=0.0](outputs/part-d/plots/learned_policies_eps00.png)

---

### Explain your results

1. **What each method learns — prediction vs. control:**
   - **Model-based learning** learns empirical transition probabilities $\hat{T}(s,a,s')$ and rewards $\hat{R}(s,a,s')$, then solves for state values $V^\pi(s)$ via synchronous policy evaluation (**prediction**).
   - **Direct evaluation (Every-Visit Monte Carlo)** and **TD(0)** are model-free **prediction** methods that estimate state values $V^\pi(s)$ directly for the supplied fixed policy without choosing actions.
   - **Q-learning** is a model-free, off-policy **control** method that learns action values $Q(s,a)$ and selects actions greedily (or $\epsilon$-greedily during training) to improve the policy beyond the baseline.

2. **Terminal updates:**
   - Gymnasium still returns a final observation tuple when `terminated=True`, so converting terminal transitions to `END` with continuation value `0.0` is essential. If an agent bootstrapped $V(s_{\text{terminal}})$ or $\max_{a'} Q(s_{\text{terminal}}, a')$ at game end instead of using `0`, values would bleed across episodes or accumulate phantom future rewards after busting/sticking.

3. **How usable aces affect decisions:**
   - Separating `usable_ace=0` and `usable_ace=1` reveals two distinct learned strategies. Without a usable ace, Q-learning learns to **stick** around 12–16 against weak dealer upcards (2–6, where the dealer frequently busts) and stick at 17+ against strong upcards (7–10, Ace). With a usable ace, hitting carries zero immediate bust risk, so Q-learning learns to **hit much more aggressively** (typically hitting soft 12–17 and often soft 18 against strong dealer cards, sticking around soft 19–21).

4. **Exploration (`eps=0.2` vs. `eps=0.0`) and coverage:**
   - With `eps = 0.2`, online training rewards stay lower (last 1k blocks: `-0.1200` to `-0.1470`) than frozen evaluation (`-0.0638` to `-0.0763`) because 20% random actions periodically hit on 20/21 or stick on low hands. However, `eps = 0.2` achieves near-complete coverage: **559–560 / 560** state-action pairs visited and **279–280 / 280** states with both actions tested.
   - With `eps = 0.0`, online training curves look higher (`-0.0610` to `-0.1070`) because no exploratory mistakes are made, and zero initialization acts as **implicit optimistic exploration** in Blackjack (since most states have negative true Q-values, once the first tried action drops below 0, greedy selection automatically switches to try the untried 0-initialized action). Even so, `eps = 0.0` leaves **16–21 states** with only one action ever tried (`539–544 / 560` pairs visited)—specifically states where the first tried action initially received a positive reward (e.g., `+1`), locking out the alternative action forever.

5. **Variation across seeds and finite-sample limits:**
   - Across seeds `11, 22, 33`, `eps = 0.2` outperformed `eps = 0.0` on seeds 11 (`-0.0690` vs `-0.0798`) and 22 (`-0.0638` vs `-0.0748`), but **seed 33 flipped** (`-0.0763` for `eps = 0.2` vs `-0.0650` for `eps = 0.0`). This occurs because constant learning rate $\alpha = 0.1$ never decays, so Q-estimates keep oscillating by $\pm 0.05$–$0.15$ around their true values even after 50,000 games—causing borderline states (like hard 12 vs. dealer 2–3, or soft 18) to occasionally flip between hit and stick depending on the most recent games.

6. **Did Q-learning improve on the baseline?**
   - **Yes, substantially and consistently across all three seeds.** Hitting below 20 busts far too often on hard 12–19, producing a fixed-policy mean reward of `-0.3531`. Both `eps = 0.2` (`-0.0697`, winning ~42.0% vs. 29.5% of hands) and `eps = 0.0` (`-0.0732`) gained roughly **+0.28 reward per game** over the baseline on every paired evaluation seed. Because Blackjack with `natural=False` inherently favors the dealer (optimal basic strategy is roughly `-0.04` to `-0.05`), achieving `-0.064` to `-0.080` shows that tabular Q-learning learned a strong—though still slightly noisy due to constant $\alpha = 0.1$ and finite 50k training—approximation to optimal play.