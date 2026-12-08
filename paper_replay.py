import csv
from dataclasses import astuple
from itertools import groupby
from pathlib import Path

from learners import (ACTIONS, ACTION_NAMES, END, EveryVisitMC, Model, QLearning,
                      TD, Transition, greedy_actions)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "paper-replay"
COMPARISON_HEADER = ("Method", "State / action", "Sweep / pass / update",
                     "Paper result", "Program result", "Difference", "Explanation")

# Numbers read from the photos, independent of the learner results.
# Update columns are old, reward, continuation, target, new.
PAPER_PASS_1 = [
    (0, 0, 0, 0, 0), (0, 1, 0, 1, .1), (0, -1, 0, -1, -.1),
    (0, 0, 0, 0, 0), (0, 0, 0, 0, 0), (0, 0, 0, 0, 0),
    (-.1, 0, .1, .1, -.08), (.1, -1, 0, -1, -.01),
]
# The last line of pass 1 shows +0.01 on paper. Pass 2 uses -0.01.
PAPER_Q_PASS_1 = PAPER_PASS_1[:-1] + [(.1, -1, 0, -1, .01)]
PAPER_TD_PASS_2 = [
    (-.08, 0, -.01, -.01, -.073), (-.01, 1, 0, 1, .091),
    (-.073, -1, 0, -1, -.1657),
    (0, 0, 0, 0, 0), (0, 0, 0, 0, 0), (0, 0, 0, 0, 0),
    (-.1657, 0, .091, .091, -.14003), (.091, -1, 0, -1, -.0181),
]
PAPER_Q_PASS_2 = [
    (-.08, 0, 0, 0, -.072), (-.01, 1, 0, 1, .091),
    (-.072, -1, 0, -1, -.1648),
    (0, 0, 0, 0, 0), (0, 0, 0, 0, 0), (0, 0, 0, 0, 0),
    (-.1648, 0, .091, .091, -.13922), (.091, -1, 0, -1, -.0181),
]


def read_histories():
    with (ROOT / "data" / "states.csv").open(newline="") as file:
        states = {
            row["label"]: (int(row["player_sum"]), int(row["dealer_showing"]), int(row["usable_ace"]))
            for row in csv.DictReader(file)
        }
    episodes = []
    with (ROOT / "data" / "paper-games.csv").open(newline="") as file:
        for game, rows in groupby(csv.DictReader(file), key=lambda row: int(row["game"])):
            episode = []
            for step, row in enumerate(rows, 1):
                terminal = row["terminated"] == "true"
                if step != int(row["step"]) or terminal != (row["next_state"] == "END"):
                    raise ValueError(f"Invalid history in game {game}, step {step}.")
                episode.append(Transition(states[row["state"]], int(row["action"]), int(row["reward"]),
                                          END if terminal else states[row["next_state"]]))
            episodes.append((game, episode))
    return states, episodes


def comparison():
    states, episodes = read_histories()
    labels = {state: label for label, state in states.items()}
    labels[END] = "END"
    transitions = [(game, step, event) for game, episode in episodes
                   for step, event in enumerate(episode, 1)]
    rows = []

    def compare(method, state, stage, paper, program, explanation):
        if isinstance(paper, str):
            difference = 0 if paper == program else "Different"
        else:
            paper = paper if isinstance(paper, tuple) else (paper,)
            program = program if isinstance(program, tuple) else (program,)
            assert len(paper) == len(program)
            difference = ", ".join(f"{actual - original:.12g}" if abs(actual - original) > 1e-12 else "0"
                                   for original, actual in zip(paper, program))
            paper = ", ".join(f"{value:.12g}" for value in paper)
            program = ", ".join(f"{value:.12g}" for value in program)
        rows.append((method, state, stage, paper, program, difference, explanation))

    model = Model()
    for _, _, event in transitions:
        model.observe(event)
    paper_model = {
        ("A", 1, "B"): (2, 2/3, 0), ("A", 1, "END"): (1, 1/3, -1),
        ("B", 0, "END"): (2, 1, 0), ("C", 1, "D"): (1, 1, 0),
        ("D", 1, "E"): (1, 1, 0), ("E", 0, "END"): (1, 1, 0),
    }
    unobserved = {("A", 0), ("B", 1), ("C", 0), ("D", 0), ("E", 1)}
    compare("Input", "D", "Dealer card", 8, states["D"][1], "Copy error in the paper state table.")
    for label, state in states.items():
        for action in ACTIONS:
            name = f"{label} / {ACTION_NAMES[action]}"
            outcomes = list(model.outcomes(state, action))
            if not outcomes:
                expected = "Unobserved" if (label, action) in unobserved else "Observed"
                compare("Model", name, "Fit", expected, "Unobserved", "No samples.")
            for next_state, count, probability, reward in outcomes:
                successor = labels[next_state]
                compare("Model", f"{name} → {successor}", "Fit", paper_model[label, action, successor],
                        (count, probability, reward), "Count, probability, mean reward.")
    for sweep, (values, _) in enumerate(model.evaluate(states.values(), 2), 1):
        for label, state in states.items():
            compare("Model", label, f"Sweep {sweep}", -1/3 if label == "A" else 0, values[state],
                    "Uses the last sweep.")

    mc = EveryVisitMC()
    paper_returns = {1: (1, 1), 2: (-1,), 3: (0, 0, 0), 4: (-1, -1)}
    for game, episode in episodes:
        for step, result in enumerate(mc.observe(episode), 1):
            compare("Monte Carlo", labels[episode[step-1].state], f"Game {game}, step {step}",
                    paper_returns[game][step-1], result, "Return for this visit.")
    for label, state in states.items():
        count = {"A": 3, "B": 2}.get(label, 1)
        compare("Monte Carlo", label, "Pass 1 final", (count, -1/3 if label == "A" else 0),
                (mc.counts[state], mc.value(state)), "Visit count, mean return.")

    td, q = TD(), QLearning()
    for learner, name, first_pass, second_pass in (
        (td, "TD(0)", PAPER_PASS_1, PAPER_TD_PASS_2),
        (q, "Q-learning", PAPER_Q_PASS_1, PAPER_Q_PASS_2),
    ):
        for pass_number, paper in enumerate((first_pass, second_pass), 1):
            for index, (game, step, event) in enumerate(transitions):
                label = labels[event.state]
                if name == "Q-learning":
                    label += f" / {ACTION_NAMES[event.action]}"
                note = "Old, reward, next, target, new."
                if name == "Q-learning" and pass_number == 1 and (game, step) == (4, 2):
                    note += " The paper misses the minus sign in the last number."
                compare(name, label, f"Pass {pass_number}, game {game}, step {step}",
                        paper[index], astuple(learner.observe(event)), note)
            if name == "TD(0)":
                final = ({"A": -.08, "B": -.01}, {"A": -.14003, "B": -.0181})[pass_number-1]
                for label, state in states.items():
                    compare(name, label, f"Pass {pass_number} final", final.get(label, 0), td.values[state],
                            "State value.")
    for label, state in states.items():
        for action in ACTIONS:
            expected = {("A", 1): -.13922, ("B", 0): -.0181}.get((label, action), 0)
            compare("Q-learning", f"{label} / {ACTION_NAMES[action]}", "Pass 2 final", expected,
                    q.values.get((state, action), 0),
                    "Action value." if q.counts[state, action] else "Initial zero. No visits.")
        greedy = "/".join(ACTION_NAMES[a] for a in greedy_actions(q.values, state))
        compare("Q-learning", label, "Greedy after pass 2", {"A": "stick", "B": "hit"}.get(label, "stick/hit"),
                greedy, "Both actions stay in the comparison.")
    return rows


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = comparison()
    with (OUTPUT / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COMPARISON_HEADER)
        writer.writerows(rows)
    columns = ("Method", "State / action", "Sweep / pass / update", "Program result", "Explanation")
    lines = ["Paper replay: four fixed games, two model sweeps, one MC pass, two TD and Q passes.",
             "gamma=1.0, alpha=0.1. Terminal continuation is zero.", " | ".join(columns)]
    lines.extend(" | ".join(str(row[index]) for index in (0, 1, 2, 4, 6)) for row in rows)
    log = "\n".join(lines) + "\n"
    (OUTPUT / "replay.txt").write_text(log, encoding="utf-8")
    print(log, end="")


if __name__ == "__main__":
    main()
