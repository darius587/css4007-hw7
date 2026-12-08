import argparse
import csv
from itertools import groupby
from pathlib import Path
from random import Random
from types import MappingProxyType

import gymnasium as gym

from learners import (ACTIONS, ACTION_NAMES, END, EveryVisitMC, Model, QLearning,
                      TD, Transition, choose_action, fixed_policy, greedy_actions)


OUTPUT = Path(__file__).resolve().parent / "outputs"
SEEDS = (11, 22, 33)
CHECKPOINTS = (100, 1_000, 10_000)
EPSILONS = (0.2, 0)
TRAIN_GAMES = 50_000
EVAL_GAMES = 10_000
BLOCK_SIZE = 1_000
ACTION_LIMIT = 100
TOLERANCE = 0.000001
MAX_SWEEPS = 10_000
STATES = [(total, dealer, ace) for ace in (0, 1)
          for total in range(4, 22) for dealer in range(1, 11)]


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def state_text(state):
    if state is END:
        return "END"
    return ":".join(str(value) for value in state)


def parse_state(text):
    if text == "END":
        return END
    total, dealer, ace = map(int, text.split(":"))
    return total, dealer, ace


def play_games(policy, seed, number, env=None, observe=None):
    """Return game number, learner transitions, raw next observations and cut-off reason."""
    if env is None:
        env = gym.make("Blackjack-v1", natural=False, sab=False)
    try:
        for game in range(1, number + 1):
            observation, _ = env.reset(seed=seed) if game == 1 else env.reset()
            state = tuple(map(int, observation))
            episode, raw_next = [], []
            reason = ""
            for _ in range(ACTION_LIMIT):
                action = policy(state)
                observation, reward, terminal, truncated, _ = env.step(action)
                next_state = tuple(map(int, observation))
                raw_next.append(next_state)
                event = Transition(state, action, reward, END if terminal else next_state)
                episode.append(event)
                if observe is not None:
                    observe(event)
                if terminal:
                    break
                if truncated:
                    reason = "environment_truncation"
                    break
                state = next_state
            else:
                reason = "player_action_limit"
            yield game, episode, raw_next, reason
    finally:
        env.close()


def outcome(game, episode, reason):
    return game, len(episode), episode[-1].reward if not reason else None, reason


def summarize(games):
    rewards = [game[2] for game in games if game[2] is not None]
    return (rewards.count(1), rewards.count(-1), rewards.count(0),
            len(games) - len(rewards), sum(rewards) / len(rewards) if rewards else None)


def collect_shared_log(seed, path):
    def rows():
        for game, episode, raw_next, reason in play_games(fixed_policy, seed, CHECKPOINTS[-1]):
            for step, (event, raw) in enumerate(zip(episode, raw_next), 1):
                yield (seed, game, step, state_text(event.state), event.action, event.reward,
                       state_text(raw), event.next_state is END, state_text(event.next_state),
                       reason if step == len(episode) else "")

    write_csv(path, ("seed", "game", "step", "observation", "action", "reward", "next_observation",
                     "terminated", "learner_next_state", "cutoff_reason"), rows())


def shared_episodes(path):
    with path.open(newline="", encoding="utf-8") as file:
        for game, group in groupby(csv.DictReader(file), key=lambda row: int(row["game"])):
            rows = list(group)
            yield game, [
                Transition(parse_state(row["observation"]), int(row["action"]),
                           float(row["reward"]), parse_state(row["learner_next_state"]))
                for row in rows
            ], rows[-1]["cutoff_reason"]


def matrix(entries):
    lines = ["| Player sum | " + " | ".join(map(str, range(1, 11))) + " |",
             "| " + " | ".join(["---"] * 11) + " |"]
    for total in range(4, 22):
        cells = [entries[total, dealer] for dealer in range(1, 11)]
        lines.append(f"| {total} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def value_text(value):
    return "—" if value is None else f"{value:.3f}"


def fixed_experiment():
    directory = OUTPUT / "fixed-policy"
    headers = ("seed", "games", "player_sum", "dealer_showing", "usable_ace", "policy_action",
               "visits", "model", "monte_carlo", "td", "model_missing_successor")
    all_values, convergence, models, cutoffs = [], [], [], []
    grids = {0: [], 1: []}
    for seed in SEEDS:
        path = directory / f"seed-{seed}-transitions.csv"
        collect_shared_log(seed, path)
        model, mc, td = Model(), EveryVisitMC(), TD()
        excluded = 0
        for game, episode, reason in shared_episodes(path):
            if reason:
                excluded += 1
                cutoffs.append((seed, game, len(episode), reason))
            else:
                mc.observe(episode)
            for event in episode:
                model.observe(event)
                td.observe(event)
            if game not in CHECKPOINTS:
                continue
            for sweeps, (values, change) in enumerate(model.evaluate(STATES, MAX_SWEEPS, TOLERANCE), 1):
                pass
            affected = model.affected_states(STATES)
            convergence.append((seed, game, sweeps, change, change <= TOLERANCE, len(values),
                                len(affected), excluded))
            for state in STATES:
                for action in ACTIONS:
                    outcomes = list(model.outcomes(state, action))
                    if outcomes:
                        for successor, count, probability, reward in outcomes:
                            models.append((seed, game, *state, action, state_text(successor), count,
                                           probability, reward, "observed"))
                    else:
                        models.append((seed, game, *state, action, "", 0, "", "", "unobserved"))
            for ace in grids:
                entries = {}
                for state in STATES:
                    total, dealer, usable = state
                    if usable != ace:
                        continue
                    visits = sum(model.counts.get((state, fixed_policy(state)), {}).values())
                    estimates = (values.get(state), mc.value(state), td.values.get(state))
                    all_values.append((seed, game, *state, fixed_policy(state), visits,
                                       *estimates, state in affected))
                    model_cell = value_text(estimates[0]) + ("*" if state in affected else "")
                    entries[total, dealer] = (f"{model_cell} / {value_text(estimates[1])} / "
                                              f"{value_text(estimates[2])} ({visits})")
                grids[ace].append(f"## Seed {seed} · {game:,} games\n\n{matrix(entries)}")
        print(f"Fixed policy seed {seed}: {CHECKPOINTS[-1]} games, {excluded} cut-offs.", flush=True)
    write_csv(directory / "values.csv", headers, all_values)
    write_csv(directory / "convergence.csv",
              ("seed", "games", "sweeps", "max_change", "converged", "observed_states",
               "affected_states", "cutoffs"), convergence)
    write_csv(directory / "model.csv", ("seed", "games", "player_sum", "dealer_showing", "usable_ace",
              "action", "next_state", "count", "probability", "mean_reward", "status"), models)
    write_csv(directory / "cutoffs.csv", ("seed", "game", "steps", "reason"), cutoffs)
    for ace, sections in grids.items():
        note = ("Each cell shows Model / Monte Carlo / TD (visits). A dash means missing. "
                "A star means that a missing successor affects the model estimate.")
        save_grid(directory, ace, "Fixed-policy values", note, sections)


def save_grid(directory, ace, title, note, sections):
    name = "usable-ace" if ace else "no-usable-ace"
    (directory / f"{name}.md").write_text(
        f"# {title} · {name.replace('-', ' ')}\n\n{note}\n\n" + "\n".join(sections), encoding="utf-8")


def training():
    directory = OUTPUT / "q-learning"
    all_blocks, grids = [], {0: [], 1: []}
    summary = []
    for seed in SEEDS:
        for epsilon in EPSILONS:
            learner, rng = QLearning(), Random(seed)

            def policy(state):
                return choose_action(learner.values, state, rng, epsilon)

            games = []
            for game, episode, _, reason in play_games(policy, seed, TRAIN_GAMES, observe=learner.observe):
                games.append(outcome(game, episode, reason))
            summary.append((seed, epsilon, *summarize(games)))
            write_csv(directory / f"training-seed-{seed}-eps-{epsilon}.csv", GAME_HEADER, games)
            for start in range(0, TRAIN_GAMES, BLOCK_SIZE):
                stop = start + BLOCK_SIZE
                all_blocks.append((seed, epsilon, start + 1, stop, *summarize(games[start:stop])))
            save_q_run(directory, seed, epsilon, learner, grids)
            print(f"Q training seed {seed}, epsilon {epsilon}: {TRAIN_GAMES} games.", flush=True)
    write_csv(directory / "training-summary.csv", ("seed", "epsilon", *RESULT_HEADER), summary)
    write_csv(directory / "training-blocks.csv", ("seed", "epsilon", "first_game", "last_game", *RESULT_HEADER),
              all_blocks)
    for ace, sections in grids.items():
        save_grid(directory, ace, "Greedy actions, Q-values and visits",
                  "H = hit, S = stick, S/H = tie. The star marks a greedy action with zero visits. "
                  "A dash means both actions have zero visits. The second table for each run shows "
                  "stick Q (visits) / hit Q (visits). A 0 with zero visits is the initial value.", sections)
    plot_training(directory, all_blocks)


GAME_HEADER = ("game", "steps", "reward", "cutoff_reason")
RESULT_HEADER = ("wins", "losses", "draws", "cutoffs", "mean_reward")


def save_q_run(directory, seed, epsilon, learner, grids):
    def rows():
        for ace in grids:
            policies, estimates = {}, {}
            for state in STATES:
                total, dealer, usable = state
                if usable != ace:
                    continue
                counts = [learner.counts[state, action] for action in ACTIONS]
                values = [learner.values.get((state, action), 0.0) for action in ACTIONS]
                greedy = greedy_actions(learner.values, state)
                action_text = "/".join(ACTION_NAMES[action] for action in greedy)
                display = "/".join("SH"[action] + ("*" if not counts[action] else "") for action in greedy)
                policies[total, dealer] = display if any(counts) else "—"
                estimates[total, dealer] = " / ".join(
                    f"{value_text(value)} ({count})" for value, count in zip(values, counts)
                ) if any(counts) else "—"
                yield (*state, *values, *counts, action_text, any(counts),
                       any(counts[action] == 0 for action in greedy))
            grids[ace].append(f"## Seed {seed} · epsilon {epsilon}\n\n"
                              f"Greedy actions\n\n{matrix(policies)}\n"
                              f"Q-values and visits\n\n{matrix(estimates)}")

    write_csv(directory / f"q-seed-{seed}-eps-{epsilon}.csv",
              ("player_sum", "dealer_showing", "usable_ace", "q_stick", "q_hit", "visits_stick",
               "visits_hit", "greedy", "state_observed", "greedy_action_unvisited"), rows())


def evaluate():
    directory = OUTPUT / "evaluation"
    results = []
    for seed in SEEDS:
        evaluation_seed = seed + 1000
        for epsilon in ("baseline", *EPSILONS):
            policy = fixed_policy
            if epsilon != "baseline":
                table = load_q_table(OUTPUT / "q-learning" / f"q-seed-{seed}-eps-{epsilon}.csv")
                rng = Random(evaluation_seed)

                def policy(state):
                    return choose_action(table, state, rng)

            games = [outcome(game, episode, reason)
                     for game, episode, _, reason in play_games(policy, evaluation_seed, EVAL_GAMES)]
            write_csv(directory / f"seed-{evaluation_seed}-{epsilon}.csv", GAME_HEADER, games)
            results.append((seed, epsilon, evaluation_seed, *summarize(games)))
            print(*results[-1], flush=True)
    write_csv(directory / "summary.csv", ("training_seed", "policy_epsilon", "evaluation_seed", *RESULT_HEADER),
              results)


def load_q_table(path):
    values = {}
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            state = tuple(int(row[name]) for name in ("player_sum", "dealer_showing", "usable_ace"))
            for action in ACTIONS:
                values[state, action] = float(row[f"q_{ACTION_NAMES[action]}"])
    return MappingProxyType(values)


def plot_training(directory, blocks):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True, layout="constrained")
    for axis, epsilon in zip(axes, EPSILONS):
        for seed in SEEDS:
            rows = [row for row in blocks if row[0:2] == (seed, epsilon)]
            axis.plot([row[3] for row in rows], [row[-1] for row in rows], label=f"Seed {seed}")
        axis.set(title=f"Epsilon {epsilon}", xlabel="Training games", xlim=(0, TRAIN_GAMES))
        axis.grid(alpha=0.25)
        axis.legend(loc="lower right")
    axes[0].set_ylabel("Mean reward per 1,000-game block")
    figure.suptitle("Blackjack-v1 Q-learning training rewards")
    figure.savefig(directory / "training-rewards.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fixed", "train", "evaluate"))
    stage = parser.parse_args().stage
    print(f"Gymnasium {gym.__version__} | Blackjack-v1 | natural=False, sab=False", flush=True)
    {"fixed": fixed_experiment, "train": training, "evaluate": evaluate}[stage]()


if __name__ == "__main__":
    main()
