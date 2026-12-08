"""Part D (1/2): Fixed-policy data collection & evaluation (Model-based, MC, TD(0)).

Usage:
    python part_d_fixed_policy.py
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import gymnasium as gym
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS = [11, 22, 33]
NUM_GAMES = 10_000
CHECKPOINTS = [100, 1_000, 10_000]
MAX_ACTIONS_PER_GAME = 100

GAMMA = 1.0
ALPHA = 0.1
MB_TOL = 1e-6
MB_MAX_SWEEPS = 10_000

OUT_ROOT = Path("outputs") / "part-d"
LOGS_DIR = OUT_ROOT / "fixed_policy_logs"
EVAL_DIR = OUT_ROOT / "fixed_policy_eval"
PLOTS_DIR = OUT_ROOT / "plots"

# Complete decision-state grid for Gymnasium Blackjack-v1
SUMS_NO_ACE = list(range(4, 22))       # 4..21
SUMS_USABLE_ACE = list(range(12, 22))  # 12..21 (ace=11 + card>=1 => >=12)
DEALER_CARDS = list(range(1, 11))      # 1..10 (1 = Ace)

State = tuple[int, int, int]  # (player_sum, dealer_showing, usable_ace_int)


def normalize_obs(obs) -> State:
    return (int(obs[0]), int(obs[1]), int(bool(obs[2])))


def fixed_policy(state: State) -> int:
    """Fixed policy: hit (1) below 20; stick (0) at 20 or 21."""
    return 1 if state[0] < 20 else 0


def format_state(state: State) -> str:
    return f"({state[0]},{state[1]},{state[2]})"


def parse_state(text: str) -> State:
    inner = text.strip().strip("()")
    p, d, a = inner.split(",")
    return (int(p), int(d), int(a))


def collect_fixed_policy_games(seed: int, log_path: Path) -> dict:
    """Collect NUM_GAMES episodes under hit-below-20 and write shared transition log."""
    env = gym.make("Blackjack-v1", natural=False, sab=False)
    cutoffs = 0
    total_transitions = 0
    wins = losses = draws = 0

    fieldnames = [
        "seed",
        "game",
        "step",
        "player_sum",
        "dealer_showing",
        "usable_ace",
        "action",
        "reward",
        "raw_next_observation",
        "learner_next_state",
        "terminated",
        "cutoff",
    ]

    with log_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for game_idx in range(1, NUM_GAMES + 1):
            if game_idx == 1:
                obs, _ = env.reset(seed=seed)
            else:
                obs, _ = env.reset()

            state = normalize_obs(obs)
            step = 0
            game_cutoff = False
            final_reward = 0.0

            while True:
                if step >= MAX_ACTIONS_PER_GAME:
                    game_cutoff = True
                    cutoffs += 1
                    break

                action = fixed_policy(state)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                step += 1
                is_done = bool(terminated or truncated)
                next_state = normalize_obs(next_obs)
                learner_next = "END" if is_done else format_state(next_state)
                r = float(reward)

                writer.writerow(
                    {
                        "seed": seed,
                        "game": game_idx,
                        "step": step,
                        "player_sum": state[0],
                        "dealer_showing": state[1],
                        "usable_ace": state[2],
                        "action": action,
                        "reward": r,
                        "raw_next_observation": format_state(next_state),
                        "learner_next_state": learner_next,
                        "terminated": is_done,
                        "cutoff": False,
                    }
                )
                total_transitions += 1

                if is_done:
                    final_reward = r
                    break
                state = next_state

            if game_cutoff:
                writer.writerow(
                    {
                        "seed": seed,
                        "game": game_idx,
                        "step": step + 1,
                        "player_sum": state[0],
                        "dealer_showing": state[1],
                        "usable_ace": state[2],
                        "action": -1,
                        "reward": 0.0,
                        "raw_next_observation": format_state(state),
                        "learner_next_state": "CUTOFF",
                        "terminated": False,
                        "cutoff": True,
                    }
                )
            else:
                if final_reward > 0:
                    wins += 1
                elif final_reward < 0:
                    losses += 1
                else:
                    draws += 1

    env.close()
    completed = NUM_GAMES - cutoffs
    mean_reward = (wins - losses) / completed if completed > 0 else float("nan")
    return {
        "seed": seed,
        "games": NUM_GAMES,
        "completed_games": completed,
        "cutoffs": cutoffs,
        "transitions": total_transitions,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "mean_reward": mean_reward,
    }


def load_episodes_from_log(log_path: Path) -> list[dict]:
    """Read back the saved transition log grouped by game in exact order."""
    episodes_by_id: dict[int, list[dict]] = defaultdict(list)
    cutoff_games: set[int] = set()

    with log_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            gid = int(row["game"])
            is_cutoff = row["cutoff"].strip().lower() == "true"
            if is_cutoff:
                cutoff_games.add(gid)
                continue
            state: State = (
                int(row["player_sum"]),
                int(row["dealer_showing"]),
                int(row["usable_ace"]),
            )
            learner_next_raw = row["learner_next_state"].strip()
            next_state: State | str = (
                "END" if learner_next_raw == "END" else parse_state(learner_next_raw)
            )
            episodes_by_id[gid].append(
                {
                    "game": gid,
                    "step": int(row["step"]),
                    "state": state,
                    "action": int(row["action"]),
                    "reward": float(row["reward"]),
                    "next_state": next_state,
                    "terminated": row["terminated"].strip().lower() == "true",
                }
            )

    episodes: list[dict] = []
    for gid in range(1, NUM_GAMES + 1):
        episodes.append(
            {
                "game": gid,
                "cutoff": gid in cutoff_games,
                "transitions": episodes_by_id[gid],
            }
        )
    return episodes


def evaluate_model_based(
    sa_counts: dict[tuple[State, int], int],
    sas_counts: dict[tuple[State, int, State | str], int],
    sas_reward_sum: dict[tuple[State, int, State | str], float],
) -> dict:
    """Synchronous policy evaluation on the learned empirical MDP."""
    observed_states = sorted(
        {s for (s, a), c in sa_counts.items() if c > 0 and a == fixed_policy(s)}
    )
    observed_set = set(observed_states)

    transitions_by_s: dict[State, list[tuple[State | str, float, float]]] = defaultdict(list)
    affected_by_missing_successor: set[State] = set()

    for (s, a, ns), cnt in sas_counts.items():
        if a != fixed_policy(s):
            continue
        prob = cnt / sa_counts[(s, a)]
        mean_r = sas_reward_sum[(s, a, ns)] / cnt
        transitions_by_s[s].append((ns, prob, mean_r))
        if ns != "END" and ns not in observed_set:
            affected_by_missing_successor.add(s)

    # Propagate missing-successor dependency backward
    changed = True
    while changed:
        changed = False
        for s in observed_states:
            if s in affected_by_missing_successor:
                continue
            for ns, _, _ in transitions_by_s[s]:
                if ns != "END" and ns in affected_by_missing_successor:
                    affected_by_missing_successor.add(s)
                    changed = True
                    break

    v: dict[State, float] = {s: 0.0 for s in observed_states}
    converged = False
    sweeps_used = 0
    max_delta = 0.0

    for sweep in range(1, MB_MAX_SWEEPS + 1):
        new_v: dict[State, float] = {}
        max_delta = 0.0
        for s in observed_states:
            val = 0.0
            for ns, prob, mean_r in transitions_by_s[s]:
                v_ns = 0.0 if (ns == "END" or ns not in observed_set) else v[ns]
                val += prob * (mean_r + GAMMA * v_ns)
            new_v[s] = val
            diff = abs(val - v[s])
            if diff > max_delta:
                max_delta = diff
        v = new_v
        sweeps_used = sweep
        if max_delta < MB_TOL:
            converged = True
            break

    return {
        "V": v,
        "converged": converged,
        "sweeps_used": sweeps_used,
        "max_delta": max_delta,
        "observed_state_count": len(observed_states),
        "affected_by_missing_successor": sorted(affected_by_missing_successor),
    }


def save_state_grid_csv(
    values: dict[State, float | int | None],
    usable_ace: int,
    out_path: Path,
    is_int: bool = False,
) -> None:
    sums = SUMS_USABLE_ACE if usable_ace == 1 else SUMS_NO_ACE
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["player_sum"] + [f"dealer_{d}" for d in DEALER_CARDS])
        for ps in sums:
            row = [ps]
            for d in DEALER_CARDS:
                val = values.get((ps, d, usable_ace))
                if val is None:
                    row.append("UNOBSERVED")
                elif is_int:
                    row.append(int(val))
                else:
                    row.append(f"{float(val):.6f}")
            writer.writerow(row)


def run_learners_on_log(seed: int, episodes: list[dict]) -> dict:
    """Feed the exact same saved games in order to Model-based, MC, and TD(0)."""
    seed_dir = EVAL_DIR / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    sa_counts: dict[tuple[State, int], int] = defaultdict(int)
    sas_counts: dict[tuple[State, int, State | str], int] = defaultdict(int)
    sas_reward_sum: dict[tuple[State, int, State | str], float] = defaultdict(float)

    mc_return_sum: dict[State, float] = defaultdict(float)
    mc_visit_counts: dict[State, int] = defaultdict(int)

    td_v: dict[State, float] = defaultdict(float)
    td_visit_counts: dict[State, int] = defaultdict(int)

    state_visits: dict[State, int] = defaultdict(int)
    excluded_cutoffs = 0

    checkpoint_results: dict[int, dict] = {}

    for ep in episodes:
        gid = ep["game"]
        transitions = ep["transitions"]
        is_cutoff = ep["cutoff"]

        if is_cutoff:
            excluded_cutoffs += 1
        else:
            # 1) Empirical model counts + 3) TD(0) online updates in exact order
            for tr in transitions:
                s = tr["state"]
                a = tr["action"]
                ns = tr["next_state"]
                r = tr["reward"]
                term = tr["terminated"] or (ns == "END")

                state_visits[s] += 1
                sa_counts[(s, a)] += 1
                sas_counts[(s, a, ns)] += 1
                sas_reward_sum[(s, a, ns)] += r

                v_old = td_v[s]
                v_next = 0.0 if term else td_v[ns]
                td_v[s] = v_old + ALPHA * (r + GAMMA * v_next - v_old)
                td_visit_counts[s] += 1

            # 2) Every-visit Monte Carlo returns
            g_ret = 0.0
            for tr in reversed(transitions):
                g_ret = tr["reward"] + GAMMA * g_ret
                s = tr["state"]
                mc_return_sum[s] += g_ret
                mc_visit_counts[s] += 1

        if gid in CHECKPOINTS:
            mb_res = evaluate_model_based(sa_counts, sas_counts, sas_reward_sum)
            v_mb: dict[State, float | None] = {s: mb_res["V"][s] for s in mb_res["V"]}
            v_mc: dict[State, float | None] = {
                s: mc_return_sum[s] / cnt for s, cnt in mc_visit_counts.items() if cnt > 0
            }
            v_td_obs: dict[State, float | None] = {
                s: td_v[s] for s, cnt in td_visit_counts.items() if cnt > 0
            }
            visits_dict: dict[State, int | None] = {
                (ps, d, ua): state_visits.get((ps, d, ua), 0)
                for ua, sums in ((0, SUMS_NO_ACE), (1, SUMS_USABLE_ACE))
                for ps in sums
                for d in DEALER_CARDS
            }

            cp_dir = seed_dir / f"cp_{gid}"
            cp_dir.mkdir(parents=True, exist_ok=True)
            for ua, tag in ((0, "no_ace"), (1, "usable_ace")):
                save_state_grid_csv(v_mb, ua, cp_dir / f"model_based_{tag}.csv")
                save_state_grid_csv(v_mc, ua, cp_dir / f"monte_carlo_{tag}.csv")
                save_state_grid_csv(v_td_obs, ua, cp_dir / f"td0_{tag}.csv")
                save_state_grid_csv(visits_dict, ua, cp_dir / f"visit_counts_{tag}.csv", is_int=True)

            total_grid_states = (len(SUMS_NO_ACE) + len(SUMS_USABLE_ACE)) * len(DEALER_CARDS)
            observed_count = len(v_mc)
            missing_count = total_grid_states - observed_count

            checkpoint_results[gid] = {
                "games": gid,
                "excluded_cutoffs": excluded_cutoffs,
                "observed_states": observed_count,
                "missing_states": missing_count,
                "total_grid_states": total_grid_states,
                "mb_converged": mb_res["converged"],
                "mb_sweeps": mb_res["sweeps_used"],
                "mb_max_delta": mb_res["max_delta"],
                "mb_affected_by_missing_successor": len(mb_res["affected_by_missing_successor"]),
                "V_mb": v_mb,
                "V_mc": v_mc,
                "V_td": v_td_obs,
                "visits": dict(state_visits),
            }

    return checkpoint_results


def plot_fixed_policy_heatmaps(seed: int, cp_res: dict, out_path: Path) -> None:
    """Plot Model-Based, Monte Carlo, and TD(0) state values at 10,000 games."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    methods = [
        ("Model-Based", cp_res["V_mb"]),
        ("Monte Carlo", cp_res["V_mc"]),
        ("TD(0)", cp_res["V_td"]),
    ]

    for row_idx, (ua, sums, title_prefix) in enumerate(
        [(0, SUMS_NO_ACE, "No Usable Ace"), (1, SUMS_USABLE_ACE, "Usable Ace")]
    ):
        for col_idx, (m_name, v_dict) in enumerate(methods):
            ax = axes[row_idx, col_idx]
            grid = np.full((len(sums), len(DEALER_CARDS)), np.nan, dtype=float)
            for i, ps in enumerate(sums):
                for j, d in enumerate(DEALER_CARDS):
                    val = v_dict.get((ps, d, ua))
                    if val is not None:
                        grid[i, j] = val
            cmap = plt.get_cmap("coolwarm").copy()
            cmap.set_bad(color="lightgray")
            im = ax.imshow(grid, origin="lower", aspect="auto", vmin=-1.0, vmax=1.0, cmap=cmap)
            ax.set_title(f"{title_prefix} — {m_name}")
            ax.set_xlabel("Dealer Showing (1=Ace)")
            ax.set_ylabel("Player Sum")
            ax.set_xticks(range(len(DEALER_CARDS)))
            ax.set_xticklabels(DEALER_CARDS)
            ax.set_yticks(range(len(sums)))
            ax.set_yticklabels(sums)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02)
    cbar.set_label("Estimated State Value V(s)")
    fig.suptitle(
        f"Fixed-Policy (Hit < 20) State Values after 10,000 Games (Seed {seed}, gray = unobserved)",
        fontsize=13,
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    summary_lines: list[str] = []
    summary_lines.append("=" * 80)
    summary_lines.append("PART D (1/2): FIXED-POLICY EVALUATION (HIT < 20; STICK >= 20)")
    summary_lines.append(f"Gymnasium version: {gym.__version__}")
    summary_lines.append("=" * 80)

    collection_stats = []
    all_seed_results = {}

    for seed in SEEDS:
        log_path = LOGS_DIR / f"seed_{seed}_games.csv"
        stats = collect_fixed_policy_games(seed, log_path)
        collection_stats.append(stats)

        episodes = load_episodes_from_log(log_path)
        cp_results = run_learners_on_log(seed, episodes)
        all_seed_results[seed] = cp_results

        summary_lines.append(
            f"\nSeed {seed}: games={stats['games']}, completed={stats['completed_games']}, "
            f"cutoffs={stats['cutoffs']}, transitions={stats['transitions']}, "
            f"W/L/D={stats['wins']}/{stats['losses']}/{stats['draws']}, "
            f"mean_reward={stats['mean_reward']:.4f}"
        )
        for cp in CHECKPOINTS:
            r = cp_results[cp]
            summary_lines.append(
                f"  Checkpoint {cp:>5d}: observed={r['observed_states']}/{r['total_grid_states']} "
                f"(missing={r['missing_states']}), MB converged={r['mb_converged']} "
                f"in {r['mb_sweeps']} sweeps (max_delta={r['mb_max_delta']:.2e}, "
                f"missing_successor_affected={r['mb_affected_by_missing_successor']})"
            )

    plot_fixed_policy_heatmaps(
        11, all_seed_results[11][10_000], PLOTS_DIR / "fixed_policy_values_seed11.png"
    )

    selected_states: list[tuple[str, State]] = [
        ("Frequent: (20, 10, no ace)", (20, 10, 0)),
        ("Frequent: (16, 10, no ace)", (16, 10, 0)),
        ("Frequent: (18, 6, no ace)", (18, 6, 0)),
        ("Frequent: (13, 10, no ace)", (13, 10, 0)),
        ("Moderate/Soft: (18, 10, usable ace)", (18, 10, 1)),
        ("Rare/Soft: (12, 6, usable ace)", (12, 6, 1)),
        ("Rare/Low: (4, 10, no ace)", (4, 10, 0)),
        ("Rare/Soft: (21, 1, usable ace)", (21, 1, 1)),
    ]

    comp_csv_path = EVAL_DIR / "selected_states_comparison.csv"
    comp_rows = []

    summary_lines.append("\n" + "-" * 80)
    summary_lines.append("SELECTED FREQUENT VS. RARE STATES (SEED 11 ACROSS CHECKPOINTS)")
    summary_lines.append("-" * 80)
    summary_lines.append(
        f"{'State':<36} {'CP':>6} {'Visits':>7} {'MB':>10} {'MC':>10} {'TD(0)':>10}"
    )

    for label, st in selected_states:
        for cp in CHECKPOINTS:
            r = all_seed_results[11][cp]
            vis = r["visits"].get(st, 0)
            mb_val = r["V_mb"].get(st)
            mc_val = r["V_mc"].get(st)
            td_val = r["V_td"].get(st)

            fmt = lambda x: "UNOBS" if x is None else f"{x:+.4f}"
            summary_lines.append(
                f"{label:<36} {cp:>6d} {vis:>7d} {fmt(mb_val):>10} {fmt(mc_val):>10} {fmt(td_val):>10}"
            )
            comp_rows.append(
                {
                    "seed": 11,
                    "label": label,
                    "state": format_state(st),
                    "checkpoint": cp,
                    "visits": vis,
                    "model_based": "UNOBSERVED" if mb_val is None else f"{mb_val:.6f}",
                    "monte_carlo": "UNOBSERVED" if mc_val is None else f"{mc_val:.6f}",
                    "td0": "UNOBSERVED" if td_val is None else f"{td_val:.6f}",
                }
            )

    with comp_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "seed",
                "label",
                "state",
                "checkpoint",
                "visits",
                "model_based",
                "monte_carlo",
                "td0",
            ],
        )
        writer.writeheader()
        writer.writerows(comp_rows)

    summary_text = "\n".join(summary_lines) + "\n"
    print(summary_text)
    (EVAL_DIR / "fixed_policy_summary.txt").write_text(summary_text, encoding="utf-8")
    (EVAL_DIR / "collection_stats.json").write_text(
        json.dumps(collection_stats, indent=2), encoding="utf-8"
    )
    print(f"Saved fixed-policy logs, checkpoint tables, and plots to {OUT_ROOT}/")


if __name__ == "__main__":
    main()