"""Part C: Exact reproduction of Part B paper calculations from fixed CSV histories.

Usage:
    python part_c_paper_replay.py
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs") / "paper-replay"
STATES_CSV = DATA_DIR / "states.csv"
GAMES_CSV = DATA_DIR / "paper-games.csv"

GAMMA = 1.0
ALPHA = 0.1
ACTION_NAMES = {0: "stick", 1: "hit"}


def load_states(path: Path) -> tuple[list[str], dict[str, dict]]:
    states: list[str] = []
    info: dict[str, dict] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            label = row["label"].strip()
            states.append(label)
            info[label] = {
                "player_sum": int(row["player_sum"]),
                "dealer_showing": int(row["dealer_showing"]),
                "usable_ace": bool(int(row["usable_ace"])),
            }
    return states, info


def load_games(path: Path) -> list[dict]:
    transitions: list[dict] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            transitions.append(
                {
                    "game": int(row["game"]),
                    "step": int(row["step"]),
                    "state": row["state"].strip(),
                    "action": int(row["action"]),
                    "next_state": row["next_state"].strip(),
                    "reward": float(row["reward"]),
                    "terminated": row["terminated"].strip().lower() == "true",
                }
            )
    return transitions


def fixed_policy_action(player_sum: int) -> int:
    """Fixed policy: hit (1) below 20; stick (0) at 20 or 21."""
    return 1 if player_sum < 20 else 0


def run_model_based(
    states: list[str],
    policy: dict[str, int],
    transitions: list[dict],
    num_sweeps: int = 2,
) -> dict:
    sa_counts: dict[tuple[str, int], int] = defaultdict(int)
    sas_counts: dict[tuple[str, int, str], int] = defaultdict(int)
    sas_reward_sum: dict[tuple[str, int, str], float] = defaultdict(float)

    for tr in transitions:
        s, a, ns, r = tr["state"], tr["action"], tr["next_state"], tr["reward"]
        sa_counts[(s, a)] += 1
        sas_counts[(s, a, ns)] += 1
        sas_reward_sum[(s, a, ns)] += r

    t_hat: dict[tuple[str, int, str], float] = {}
    r_hat: dict[tuple[str, int, str], float] = {}
    for (s, a, ns), cnt in sorted(sas_counts.items()):
        t_hat[(s, a, ns)] = cnt / sa_counts[(s, a)]
        r_hat[(s, a, ns)] = sas_reward_sum[(s, a, ns)] / cnt

    unobserved_pairs = [
        (s, a) for s in states for a in (0, 1) if sa_counts[(s, a)] == 0
    ]

    sweeps: list[dict[str, float]] = [{s: 0.0 for s in states}]
    for _ in range(num_sweeps):
        prev_v = sweeps[-1]
        next_v: dict[str, float] = {}
        for s in states:
            a = policy[s]
            val = 0.0
            for (st, act, ns), prob in t_hat.items():
                if st == s and act == a:
                    v_ns = 0.0 if ns == "END" else prev_v[ns]
                    val += prob * (r_hat[(st, act, ns)] + GAMMA * v_ns)
            next_v[s] = val
        sweeps.append(next_v)

    return {
        "sa_counts": dict(sa_counts),
        "sas_counts": dict(sas_counts),
        "T": t_hat,
        "R": r_hat,
        "unobserved_pairs": unobserved_pairs,
        "sweeps": sweeps,
    }


def run_monte_carlo(states: list[str], transitions: list[dict]) -> dict:
    episodes: dict[int, list[dict]] = defaultdict(list)
    for tr in transitions:
        episodes[tr["game"]].append(tr)

    visit_returns: list[dict] = []
    returns_by_state: dict[str, list[float]] = {s: [] for s in states}

    for gid in sorted(episodes.keys()):
        ep = sorted(episodes[gid], key=lambda x: x["step"])
        g_return = 0.0
        ep_rows = []
        for tr in reversed(ep):
            g_return = tr["reward"] + GAMMA * g_return
            ep_rows.append(
                {
                    "game": gid,
                    "step": tr["step"],
                    "state": tr["state"],
                    "return": g_return,
                }
            )
        for row in reversed(ep_rows):
            visit_returns.append(row)
            returns_by_state[row["state"]].append(row["return"])

    v_mc: dict[str, float | None] = {}
    counts: dict[str, int] = {}
    for s in states:
        rets = returns_by_state[s]
        counts[s] = len(rets)
        v_mc[s] = (sum(rets) / len(rets)) if rets else None

    return {
        "visit_returns": visit_returns,
        "returns_by_state": returns_by_state,
        "counts": counts,
        "V": v_mc,
    }


def run_td0(states: list[str], transitions: list[dict], num_passes: int = 2) -> dict:
    v_td = {s: 0.0 for s in states}
    updates: list[dict] = []
    pass_snapshots: dict[int, dict[str, float]] = {}

    for p in range(1, num_passes + 1):
        for tr in transitions:
            s = tr["state"]
            ns = tr["next_state"]
            r = tr["reward"]
            terminal = tr["terminated"] or (ns == "END")

            v_old = v_td[s]
            v_next = 0.0 if terminal else v_td[ns]
            target = r + GAMMA * v_next
            v_new = v_old + ALPHA * (target - v_old)
            v_td[s] = v_new

            updates.append(
                {
                    "pass": p,
                    "game": tr["game"],
                    "step": tr["step"],
                    "state": s,
                    "action": tr["action"],
                    "next_state": ns,
                    "reward": r,
                    "v_old": v_old,
                    "v_next": v_next,
                    "target": target,
                    "v_new": v_new,
                }
            )
        pass_snapshots[p] = dict(v_td)

    return {"updates": updates, "pass_snapshots": pass_snapshots, "V": v_td}


def run_q_learning(
    states: list[str], transitions: list[dict], num_passes: int = 2
) -> dict:
    q_table = {(s, a): 0.0 for s in states for a in (0, 1)}
    updates: list[dict] = []
    pass_snapshots: dict[int, dict[tuple[str, int], float]] = {}

    for p in range(1, num_passes + 1):
        for tr in transitions:
            s = tr["state"]
            a = tr["action"]
            ns = tr["next_state"]
            r = tr["reward"]
            terminal = tr["terminated"] or (ns == "END")

            q_old = q_table[(s, a)]
            max_q_next = 0.0 if terminal else max(q_table[(ns, 0)], q_table[(ns, 1)])
            target = r + GAMMA * max_q_next
            q_new = q_old + ALPHA * (target - q_old)
            q_table[(s, a)] = q_new

            updates.append(
                {
                    "pass": p,
                    "game": tr["game"],
                    "step": tr["step"],
                    "state": s,
                    "action": a,
                    "next_state": ns,
                    "reward": r,
                    "q_old": q_old,
                    "max_q_next": max_q_next,
                    "target": target,
                    "q_new": q_new,
                }
            )
        pass_snapshots[p] = dict(q_table)

    greedy: dict[str, str] = {}
    for s in states:
        q_stick = q_table[(s, 0)]
        q_hit = q_table[(s, 1)]
        if q_stick > q_hit:
            greedy[s] = "stick (0)"
        elif q_hit > q_stick:
            greedy[s] = "hit (1)"
        else:
            greedy[s] = "tie (stick / hit)"

    return {
        "updates": updates,
        "pass_snapshots": pass_snapshots,
        "Q": q_table,
        "greedy": greedy,
    }


def build_comparison_rows(
    states: list[str], mb: dict, mc: dict, td: dict, ql: dict
) -> list[dict]:
    """Compare exact Part B paper calculations against program results."""
    paper_mb_v1 = {"A": -1.0 / 3.0, "B": 0.0, "C": 0.0, "D": 0.0, "E": 0.0}
    paper_mb_v2 = {"A": -1.0 / 3.0, "B": 0.0, "C": 0.0, "D": 0.0, "E": 0.0}
    paper_mc = {"A": -1.0 / 3.0, "B": 0.0, "C": 0.0, "D": 0.0, "E": 0.0}
    paper_td_p1 = {"A": -0.08, "B": -0.01, "C": 0.0, "D": 0.0, "E": 0.0}
    paper_td_p2 = {"A": -0.14003, "B": -0.0181, "C": 0.0, "D": 0.0, "E": 0.0}
    paper_q_p1 = {
        ("A", 0): 0.0, ("A", 1): -0.08,
        ("B", 0): -0.01, ("B", 1): 0.0,
        ("C", 0): 0.0, ("C", 1): 0.0,
        ("D", 0): 0.0, ("D", 1): 0.0,
        ("E", 0): 0.0, ("E", 1): 0.0,
    }
    paper_q_p2 = {
        ("A", 0): 0.0, ("A", 1): -0.13922,
        ("B", 0): -0.0181, ("B", 1): 0.0,
        ("C", 0): 0.0, ("C", 1): 0.0,
        ("D", 0): 0.0, ("D", 1): 0.0,
        ("E", 0): 0.0, ("E", 1): 0.0,
    }

    rows: list[dict] = []

    def add_row(method: str, target: str, stage: str, paper_val: float, prog_val: float) -> None:
        diff = prog_val - paper_val
        if abs(diff) < 1e-12:
            expl = "Exact match (within float precision)"
        else:
            expl = "Discrepancy — verify paper calculation"
        rows.append(
            {
                "Method": method,
                "State / action": target,
                "Sweep / pass / update": stage,
                "Paper result": f"{paper_val:.6f}",
                "Program result": f"{prog_val:.6f}",
                "Difference": f"{diff:+.2e}",
                "Explanation": expl,
            }
        )

    for s in states:
        add_row("Model-based", s, "Sweep 1 (V1)", paper_mb_v1[s], mb["sweeps"][1][s])
    for s in states:
        add_row("Model-based", s, "Sweep 2 (V2)", paper_mb_v2[s], mb["sweeps"][2][s])
    for s in states:
        add_row("Monte Carlo", s, "Pass 1 (Final)", paper_mc[s], mc["V"][s])
    for s in states:
        add_row("TD(0)", s, "After Pass 1", paper_td_p1[s], td["pass_snapshots"][1][s])
    for s in states:
        add_row("TD(0)", s, "After Pass 2 (Final)", paper_td_p2[s], td["pass_snapshots"][2][s])
    for s in states:
        for a in (0, 1):
            label = f"({s}, {ACTION_NAMES[a]})"
            add_row("Q-learning", label, "After Pass 1", paper_q_p1[(s, a)], ql["pass_snapshots"][1][(s, a)])
    for s in states:
        for a in (0, 1):
            label = f"({s}, {ACTION_NAMES[a]})"
            add_row("Q-learning", label, "After Pass 2 (Final)", paper_q_p2[(s, a)], ql["pass_snapshots"][2][(s, a)])

    return rows


def format_report(
    states: list[str],
    state_info: dict[str, dict],
    policy: dict[str, int],
    mb: dict,
    mc: dict,
    td: dict,
    ql: dict,
    comp_rows: list[dict],
) -> str:
    lines: list[str] = []
    lines.append("=" * 80)
    lines.append("PART C: FIXED-HISTORY PAPER REPLAY (data/paper-games.csv)")
    lines.append("=" * 80)
    lines.append(f"Parameters: gamma={GAMMA}, alpha={ALPHA}, initial V=0, Q=0")
    lines.append("States and fixed policy (hit < 20, stick >= 20):")
    for s in states:
        inf = state_info[s]
        lines.append(
            f"  {s}: sum={inf['player_sum']}, dealer={inf['dealer_showing']}, "
            f"usable_ace={int(inf['usable_ace'])} -> pi({s})={ACTION_NAMES[policy[s]]}"
        )

    lines.append("\n" + "-" * 80)
    lines.append("1. MODEL-BASED LEARNING")
    lines.append("-" * 80)
    lines.append("Observed (s, a, s') counts, transition probabilities T_hat, mean rewards R_hat:")
    for (s, a, ns), cnt in sorted(mb["sas_counts"].items()):
        total = mb["sa_counts"][(s, a)]
        lines.append(
            f"  ({s}, {ACTION_NAMES[a]:5s}, {ns:3s}): count={cnt}/{total}, "
            f"T={mb['T'][(s, a, ns)]:.6f}, R={mb['R'][(s, a, ns)]:.6f}"
        )
    unobs_str = ", ".join(f"({s}, {ACTION_NAMES[a]})" for s, a in mb["unobserved_pairs"])
    lines.append(f"Unobserved (s, a) pairs: {unobs_str}")

    lines.append("\nSynchronous Policy Evaluation Sweeps:")
    lines.append(f"{'State':<6} {'Policy':<7} {'V0':>10} {'V1':>12} {'V2':>12}")
    for s in states:
        lines.append(
            f"{s:<6} {ACTION_NAMES[policy[s]]:<7} "
            f"{mb['sweeps'][0][s]:>10.6f} {mb['sweeps'][1][s]:>12.6f} {mb['sweeps'][2][s]:>12.6f}"
        )

    lines.append("\n" + "-" * 80)
    lines.append("2. DIRECT EVALUATION (EVERY-VISIT MONTE CARLO)")
    lines.append("-" * 80)
    lines.append("Returns per nonterminal visit:")
    for row in mc["visit_returns"]:
        lines.append(
            f"  Game {row['game']}, Step {row['step']}, State {row['state']}: G = {row['return']:+.1f}"
        )
    lines.append("\nFinal Monte Carlo Table:")
    lines.append(f"{'State':<6} {'Count':>6} {'Returns':<22} {'V_MC':>12}")
    for s in states:
        rets_str = str([int(x) for x in mc["returns_by_state"][s]])
        lines.append(f"{s:<6} {mc['counts'][s]:>6d} {rets_str:<22} {mc['V'][s]:>12.6f}")

    lines.append("\n" + "-" * 80)
    lines.append("3. TD(0) LEARNING (2 PASSES)")
    lines.append("-" * 80)
    for p in (1, 2):
        lines.append(f"\nPass {p}:")
        lines.append(
            f"  {'G.S':<5} {'Transition':<12} {'r':>5} {'V_old':>10} {'V_next':>10} {'target':>10} {'V_new':>10}"
        )
        for u in td["updates"]:
            if u["pass"] == p:
                trans = f"{u['state']}->{u['next_state']}"
                lines.append(
                    f"  {u['game']}.{u['step']:<3} {trans:<12} {u['reward']:>5.1f} "
                    f"{u['v_old']:>10.6f} {u['v_next']:>10.6f} {u['target']:>10.6f} {u['v_new']:>10.6f}"
                )
    lines.append("\nFinal TD(0) Table:")
    lines.append(f"{'State':<6} {'After Pass 1':>14} {'After Pass 2':>14}")
    for s in states:
        lines.append(
            f"{s:<6} {td['pass_snapshots'][1][s]:>14.6f} {td['pass_snapshots'][2][s]:>14.6f}"
        )

    lines.append("\n" + "-" * 80)
    lines.append("4. Q-LEARNING (2 PASSES)")
    lines.append("-" * 80)
    for p in (1, 2):
        lines.append(f"\nPass {p}:")
        lines.append(
            f"  {'G.S':<5} {'(s,a)->s\'':<16} {'r':>5} {'Q_old':>10} {'maxQ_ns':>10} {'target':>10} {'Q_new':>10}"
        )
        for u in ql["updates"]:
            if u["pass"] == p:
                trans = f"({u['state']},{ACTION_NAMES[u['action']]})->{u['next_state']}"
                lines.append(
                    f"  {u['game']}.{u['step']:<3} {trans:<16} {u['reward']:>5.1f} "
                    f"{u['q_old']:>10.6f} {u['max_q_next']:>10.6f} {u['target']:>10.6f} {u['q_new']:>10.6f}"
                )
    lines.append("\nFinal Q-Table (after Pass 2):")
    lines.append(f"{'State':<6} {'Q(s, stick)':>14} {'Q(s, hit)':>14} {'Greedy action':<20}")
    for s in states:
        lines.append(
            f"{s:<6} {ql['Q'][(s, 0)]:>14.6f} {ql['Q'][(s, 1)]:>14.6f}   {ql['greedy'][s]:<20}"
        )

    lines.append("\n" + "-" * 80)
    lines.append("PAPER VS. PROGRAM COMPARISON SUMMARY")
    lines.append("-" * 80)
    max_abs_diff = max(abs(float(r["Difference"])) for r in comp_rows)
    lines.append(f"Total compared entries: {len(comp_rows)}")
    lines.append(f"Max absolute difference: {max_abs_diff:.2e}")
    return "\n".join(lines) + "\n"


def save_comparison_outputs(comp_rows: list[dict], out_dir: Path) -> None:
    fieldnames = [
        "Method",
        "State / action",
        "Sweep / pass / update",
        "Paper result",
        "Program result",
        "Difference",
        "Explanation",
    ]
    csv_path = out_dir / "comparison_table.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(comp_rows)

    md_path = out_dir / "comparison_table.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("| " + " | ".join(fieldnames) + " |\n")
        f.write("| " + " | ".join("---" for _ in fieldnames) + " |\n")
        for r in comp_rows:
            f.write("| " + " | ".join(r[col] for col in fieldnames) + " |\n")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    states, state_info = load_states(STATES_CSV)
    transitions = load_games(GAMES_CSV)
    policy = {s: fixed_policy_action(state_info[s]["player_sum"]) for s in states}

    mb = run_model_based(states, policy, transitions, num_sweeps=2)
    mc = run_monte_carlo(states, transitions)
    td = run_td0(states, transitions, num_passes=2)
    ql = run_q_learning(states, transitions, num_passes=2)
    comp_rows = build_comparison_rows(states, mb, mc, td, ql)

    report_text = format_report(states, state_info, policy, mb, mc, td, ql, comp_rows)
    print(report_text)

    (OUTPUT_DIR / "replay_report.txt").write_text(report_text, encoding="utf-8")
    save_comparison_outputs(comp_rows, OUTPUT_DIR)

    json_payload = {
        "model_based": {
            "sweeps": mb["sweeps"],
            "T": {f"{s},{ACTION_NAMES[a]},{ns}": v for (s, a, ns), v in mb["T"].items()},
            "R": {f"{s},{ACTION_NAMES[a]},{ns}": v for (s, a, ns), v in mb["R"].items()},
        },
        "monte_carlo": {
            "counts": mc["counts"],
            "V": mc["V"],
        },
        "td0": {
            "pass_1": td["pass_snapshots"][1],
            "pass_2": td["pass_snapshots"][2],
        },
        "q_learning": {
            "pass_1": {f"{s},{ACTION_NAMES[a]}": v for (s, a), v in ql["pass_snapshots"][1].items()},
            "pass_2": {f"{s},{ACTION_NAMES[a]}": v for (s, a), v in ql["pass_snapshots"][2].items()},
            "greedy": ql["greedy"],
        },
    }
    (OUTPUT_DIR / "final_tables.json").write_text(
        json.dumps(json_payload, indent=2), encoding="utf-8"
    )
    print(f"Saved Part C outputs to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()