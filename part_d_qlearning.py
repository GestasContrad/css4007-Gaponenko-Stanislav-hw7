"""Part D (2/2): Q-learning training (eps=0.2 and eps=0.0), frozen evaluation & plots.

Usage:
    python part_d_qlearning.py
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import gymnasium as gym
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

TRAIN_SEEDS = [11, 22, 33]
EVAL_SEEDS = {11: 1011, 22: 1022, 33: 1033}
EPSILONS = [0.2, 0.0]

TRAIN_GAMES = 50_000
BLOCK_SIZE = 1_000
EVAL_GAMES = 10_000
MAX_ACTIONS_PER_GAME = 100

GAMMA = 1.0
ALPHA = 0.1

OUT_ROOT = Path("outputs") / "part-d"
QL_DIR = OUT_ROOT / "q_learning"
PLOTS_DIR = OUT_ROOT / "plots"

SUMS_NO_ACE = list(range(4, 22))
SUMS_USABLE_ACE = list(range(12, 22))
DEALER_CARDS = list(range(1, 11))

State = tuple[int, int, int]


def normalize_obs(obs) -> State:
    return (int(obs[0]), int(obs[1]), int(bool(obs[2])))


def fixed_policy(state: State) -> int:
    """Baseline fixed policy: hit (1) below 20; stick (0) at 20 or 21."""
    return 1 if state[0] < 20 else 0


def greedy_action(
    q_table: dict[tuple[State, int], float], state: State, rng: np.random.Generator
) -> int:
    q_stick = q_table[(state, 0)]
    q_hit = q_table[(state, 1)]
    if q_stick > q_hit:
        return 0
    if q_hit > q_stick:
        return 1
    return int(rng.integers(0, 2))


def choose_action_eps_greedy(
    q_table: dict[tuple[State, int], float],
    state: State,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    if epsilon > 0.0 and rng.random() < epsilon:
        return int(rng.integers(0, 2))
    return greedy_action(q_table, state, rng)


def train_q_learning(seed: int, epsilon: float) -> dict:
    """Train tabular Q-learning for TRAIN_GAMES with seeded environment and RNG."""
    env = gym.make("Blackjack-v1", natural=False, sab=False)
    rng = np.random.default_rng(seed)

    q_table: dict[tuple[State, int], float] = defaultdict(float)
    sa_counts: dict[tuple[State, int], int] = defaultdict(int)

    block_means: list[float] = []
    block_rewards: list[float] = []
    cutoffs = 0

    for game_idx in range(1, TRAIN_GAMES + 1):
        if game_idx == 1:
            obs, _ = env.reset(seed=seed)
        else:
            obs, _ = env.reset()

        state = normalize_obs(obs)
        steps = 0
        game_cutoff = False
        final_reward = 0.0

        while True:
            if steps >= MAX_ACTIONS_PER_GAME:
                game_cutoff = True
                cutoffs += 1
                break

            action = choose_action_eps_greedy(q_table, state, epsilon, rng)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            steps += 1
            is_done = bool(terminated or truncated)
            r = float(reward)

            sa_counts[(state, action)] += 1
            q_old = q_table[(state, action)]

            if is_done:
                max_q_next = 0.0
            else:
                next_state = normalize_obs(next_obs)
                max_q_next = max(q_table[(next_state, 0)], q_table[(next_state, 1)])

            target = r + GAMMA * max_q_next
            q_table[(state, action)] = q_old + ALPHA * (target - q_old)

            if is_done:
                final_reward = r
                break
            state = next_state

        if not game_cutoff:
            block_rewards.append(final_reward)

        if game_idx % BLOCK_SIZE == 0:
            mean_r = float(np.mean(block_rewards)) if block_rewards else float("nan")
            block_means.append(mean_r)
            block_rewards = []

    env.close()
    return {
        "seed": seed,
        "epsilon": epsilon,
        "Q": q_table,
        "sa_counts": sa_counts,
        "block_means": block_means,
        "cutoffs": cutoffs,
    }


def evaluate_policy(
    policy_kind: str,
    eval_seed: int,
    q_table: dict[tuple[State, int], float] | None = None,
) -> dict:
    """Evaluate a frozen greedy Q-table or fixed baseline for EVAL_GAMES."""
    env = gym.make("Blackjack-v1", natural=False, sab=False)
    eval_rng = np.random.default_rng(eval_seed)

    wins = losses = draws = cutoffs = 0

    for game_idx in range(1, EVAL_GAMES + 1):
        if game_idx == 1:
            obs, _ = env.reset(seed=eval_seed)
        else:
            obs, _ = env.reset()

        state = normalize_obs(obs)
        steps = 0
        game_cutoff = False
        final_reward = 0.0

        while True:
            if steps >= MAX_ACTIONS_PER_GAME:
                game_cutoff = True
                cutoffs += 1
                break

            if policy_kind == "fixed":
                action = fixed_policy(state)
            else:
                assert q_table is not None
                action = greedy_action(q_table, state, eval_rng)

            next_obs, reward, terminated, truncated, _ = env.step(action)
            steps += 1
            is_done = bool(terminated or truncated)
            r = float(reward)

            if is_done:
                final_reward = r
                break
            state = normalize_obs(next_obs)

        if not game_cutoff:
            if final_reward > 0:
                wins += 1
            elif final_reward < 0:
                losses += 1
            else:
                draws += 1

    env.close()
    completed = EVAL_GAMES - cutoffs
    mean_reward = (wins - losses) / completed if completed > 0 else float("nan")
    return {
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "cutoffs": cutoffs,
        "mean_reward": mean_reward,
    }


def save_q_artifacts(train_res: dict, out_dir: Path) -> None:
    """Save Q-tables, state-action visit counts, and greedy hit/stick tables split by usable ace."""
    out_dir.mkdir(parents=True, exist_ok=True)
    q_table = train_res["Q"]
    sa_counts = train_res["sa_counts"]

    for ua, tag, sums in (
        (0, "no_ace", SUMS_NO_ACE),
        (1, "usable_ace", SUMS_USABLE_ACE),
    ):
        for act, act_name in ((0, "stick"), (1, "hit")):
            q_path = out_dir / f"q_{act_name}_{tag}.csv"
            c_path = out_dir / f"counts_{act_name}_{tag}.csv"
            with q_path.open("w", encoding="utf-8", newline="") as fq, c_path.open(
                "w", encoding="utf-8", newline=""
            ) as fc:
                wq = csv.writer(fq)
                wc = csv.writer(fc)
                header = ["player_sum"] + [f"dealer_{d}" for d in DEALER_CARDS]
                wq.writerow(header)
                wc.writerow(header)
                for ps in sums:
                    rq = [ps]
                    rc = [ps]
                    for d in DEALER_CARDS:
                        st = (ps, d, ua)
                        cnt = sa_counts.get((st, act), 0)
                        rc.append(cnt)
                        rq.append(f"{q_table[(st, act)]:.6f}" if cnt > 0 else "UNVISITED(0.0)")
                    wq.writerow(rq)
                    wc.writerow(rc)

        pol_path = out_dir / f"policy_{tag}.csv"
        with pol_path.open("w", encoding="utf-8", newline="") as fp:
            wp = csv.writer(fp)
            wp.writerow(["player_sum"] + [f"dealer_{d}" for d in DEALER_CARDS])
            for ps in sums:
                row = [ps]
                for d in DEALER_CARDS:
                    st = (ps, d, ua)
                    c0 = sa_counts.get((st, 0), 0)
                    c1 = sa_counts.get((st, 1), 0)
                    if c0 == 0 and c1 == 0:
                        row.append("UNVISITED")
                    else:
                        q0, q1 = q_table[(st, 0)], q_table[(st, 1)]
                        if q0 > q1:
                            row.append("S")
                        elif q1 > q0:
                            row.append("H")
                        else:
                            row.append("TIE")
                wp.writerow(row)


def plot_training_curves(
    train_results: dict[tuple[float, int], dict],
    eval_rows: list[dict],
    out_path: Path,
) -> None:
    """Plot 1,000-game block training curves and clearly contrast with frozen evaluation."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True, constrained_layout=True)
    x_games = np.arange(BLOCK_SIZE, TRAIN_GAMES + 1, BLOCK_SIZE)
    colors = {11: "#1f77b4", 22: "#ff7f0e", 33: "#2ca02c"}

    baseline_evals = [
        r["mean_reward"] for r in eval_rows if r["policy_label"] == "Fixed baseline (hit < 20)"
    ]
    baseline_avg = float(np.mean(baseline_evals))

    for idx, eps in enumerate(EPSILONS):
        ax = axes[idx]
        for seed in TRAIN_SEEDS:
            tr = train_results[(eps, seed)]
            ax.plot(
                x_games,
                tr["block_means"],
                color=colors[seed],
                alpha=0.85,
                linewidth=1.5,
                label=f"Train (seed {seed}, 1k-game blocks)",
            )
            ev_match = [
                r["mean_reward"]
                for r in eval_rows
                if r["train_seed"] == seed and r["policy_label"] == f"Q-learning (eps={eps})"
            ][0]
            ax.axhline(
                ev_match,
                color=colors[seed],
                linestyle="--",
                linewidth=1.2,
                alpha=0.9,
                label=f"Frozen Eval (seed {EVAL_SEEDS[seed]}): {ev_match:+.4f}",
            )

        ax.axhline(
            baseline_avg,
            color="black",
            linestyle=":",
            linewidth=1.8,
            label=f"Fixed Baseline Eval Mean: {baseline_avg:+.4f}",
        )
        ax.set_title(f"Q-learning Training vs. Frozen Evaluation (epsilon = {eps})")
        ax.set_xlabel("Training Games (1,000-game blocks)")
        if idx == 0:
            ax.set_ylabel("Mean Reward per Game")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")

    fig.suptitle(
        "Blackjack Q-learning: Online Training Curves (solid) vs. Frozen Greedy Evaluation (dashed)",
        fontsize=13,
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_learned_policies(
    train_results: dict[tuple[float, int], dict],
    epsilon: float,
    out_path: Path,
) -> None:
    """Plot greedy hit/stick policy heatmaps separated by usable ace for all 3 seeds."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5), constrained_layout=True)
    cmap = ListedColormap(["#3b82f6", "#f97316", "#facc15", "#d1d5db"])

    for row_idx, (ua, sums, ace_title) in enumerate(
        [(0, SUMS_NO_ACE, "No Usable Ace"), (1, SUMS_USABLE_ACE, "Usable Ace")]
    ):
        for col_idx, seed in enumerate(TRAIN_SEEDS):
            ax = axes[row_idx, col_idx]
            tr = train_results[(epsilon, seed)]
            q_table = tr["Q"]
            sa_counts = tr["sa_counts"]

            grid = np.zeros((len(sums), len(DEALER_CARDS)), dtype=int)
            for i, ps in enumerate(sums):
                for j, d in enumerate(DEALER_CARDS):
                    st = (ps, d, ua)
                    c0 = sa_counts.get((st, 0), 0)
                    c1 = sa_counts.get((st, 1), 0)
                    if c0 == 0 and c1 == 0:
                        code = 3
                        txt = "U"
                    else:
                        q0, q1 = q_table[(st, 0)], q_table[(st, 1)]
                        if q0 > q1:
                            code = 0
                            txt = "S"
                        elif q1 > q0:
                            code = 1
                            txt = "H"
                        else:
                            code = 2
                            txt = "T"
                    grid[i, j] = code
                    ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color="black")

            ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=3)
            ax.set_title(f"{ace_title} — Seed {seed}")
            ax.set_xlabel("Dealer Showing (1=Ace)")
            ax.set_ylabel("Player Sum")
            ax.set_xticks(range(len(DEALER_CARDS)))
            ax.set_xticklabels(DEALER_CARDS)
            ax.set_yticks(range(len(sums)))
            ax.set_yticklabels(sums)

    fig.suptitle(
        f"Learned Greedy Policy (epsilon={epsilon}, 50,000 games) — S=Stick (blue), H=Hit (orange), T=Tie, U=Unvisited",
        fontsize=12.5,
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    QL_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    train_results: dict[tuple[float, int], dict] = {}
    eval_rows: list[dict] = []

    for eps in EPSILONS:
        for seed in TRAIN_SEEDS:
            res = train_q_learning(seed=seed, epsilon=eps)
            train_results[(eps, seed)] = res
            tag = f"eps_{eps:.1f}_seed_{seed}"
            save_q_artifacts(res, QL_DIR / tag)

    blocks_csv = QL_DIR / "training_blocks.csv"
    with blocks_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epsilon", "train_seed", "block_end_game", "mean_reward"])
        for eps in EPSILONS:
            for seed in TRAIN_SEEDS:
                for b_idx, m_val in enumerate(train_results[(eps, seed)]["block_means"], start=1):
                    writer.writerow([eps, seed, b_idx * BLOCK_SIZE, f"{m_val:.6f}"])

    for seed in TRAIN_SEEDS:
        ev_seed = EVAL_SEEDS[seed]

        base_ev = evaluate_policy("fixed", eval_seed=ev_seed)
        eval_rows.append(
            {
                "train_seed": seed,
                "policy_label": "Fixed baseline (hit < 20)",
                "eval_seed": ev_seed,
                **base_ev,
            }
        )

        for eps in EPSILONS:
            q_ev = evaluate_policy(
                "q_learning",
                eval_seed=ev_seed,
                q_table=train_results[(eps, seed)]["Q"],
            )
            eval_rows.append(
                {
                    "train_seed": seed,
                    "policy_label": f"Q-learning (eps={eps})",
                    "eval_seed": ev_seed,
                    **q_ev,
                }
            )

    eval_csv = QL_DIR / "evaluation_summary.csv"
    with eval_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "train_seed",
                "policy_label",
                "eval_seed",
                "wins",
                "losses",
                "draws",
                "cutoffs",
                "mean_reward",
            ],
        )
        writer.writeheader()
        for r in eval_rows:
            row_out = dict(r)
            row_out["mean_reward"] = f"{r['mean_reward']:.6f}"
            writer.writerow(row_out)

    eval_md = QL_DIR / "evaluation_summary.md"
    md_lines = [
        "| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in eval_rows:
        md_lines.append(
            f"| {r['train_seed']} | {r['policy_label']} | {r['eval_seed']} | "
            f"{r['wins']} | {r['losses']} | {r['draws']} | {r['cutoffs']} | {r['mean_reward']:+.4f} |"
        )
    eval_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    summary_lines = [
        "=" * 92,
        "PART D (2/2): Q-LEARNING TRAINING & FROZEN EVALUATION SUMMARY",
        f"Gymnasium version: {gym.__version__}",
        "=" * 92,
        "",
        "Training summary (50,000 games each, alpha=0.1, gamma=1.0):",
    ]
    total_possible_sa = (len(SUMS_NO_ACE) + len(SUMS_USABLE_ACE)) * len(DEALER_CARDS) * 2
    for eps in EPSILONS:
        for seed in TRAIN_SEEDS:
            tr = train_results[(eps, seed)]
            visited_sa = sum(1 for c in tr["sa_counts"].values() if c > 0)
            both_actions_states = sum(
                1
                for ua, sums in ((0, SUMS_NO_ACE), (1, SUMS_USABLE_ACE))
                for ps in sums
                for d in DEALER_CARDS
                if tr["sa_counts"].get(((ps, d, ua), 0), 0) > 0
                and tr["sa_counts"].get(((ps, d, ua), 1), 0) > 0
            )
            summary_lines.append(
                f"  eps={eps:.1f}, seed={seed}: cutoffs={tr['cutoffs']}, "
                f"visited (s,a)={visited_sa}/{total_possible_sa}, "
                f"states with BOTH actions tried={both_actions_states}/280, "
                f"first_1k_mean={tr['block_means'][0]:+.4f}, "
                f"last_1k_mean={tr['block_means'][-1]:+.4f}"
            )

    summary_lines.append(
        "\nFrozen Evaluation (10,000 new games each, greedy, no exploration, no updates):"
    )
    summary_lines.extend(md_lines)

    summary_lines.append("\nMean across 3 evaluation seeds:")
    for label in [
        "Fixed baseline (hit < 20)",
        "Q-learning (eps=0.2)",
        "Q-learning (eps=0.0)",
    ]:
        vals = [r["mean_reward"] for r in eval_rows if r["policy_label"] == label]
        summary_lines.append(
            f"  {label:<28}: mean={np.mean(vals):+.4f}, std={np.std(vals, ddof=0):.4f}, "
            f"per-seed={[round(v, 4) for v in vals]}"
        )

    summary_text = "\n".join(summary_lines) + "\n"
    print(summary_text)
    (QL_DIR / "q_learning_summary.txt").write_text(summary_text, encoding="utf-8")

    plot_training_curves(train_results, eval_rows, PLOTS_DIR / "training_curves_eps02_vs_eps00.png")
    plot_learned_policies(train_results, 0.2, PLOTS_DIR / "learned_policies_eps02.png")
    plot_learned_policies(train_results, 0.0, PLOTS_DIR / "learned_policies_eps00.png")
    print(f"Saved Q-learning tables, evaluation summary, and plots to {OUT_ROOT}/")


if __name__ == "__main__":
    main()