from collections import Counter, defaultdict
from dataclasses import dataclass


STICK, HIT = ACTIONS = (0, 1)
ACTION_NAMES = ("stick", "hit")
GAMMA = 1.0
ALPHA = 0.1
State = tuple[int, int, int]
END = None


@dataclass(frozen=True)
class Transition:
    state: State
    action: int
    reward: float
    next_state: State | None


@dataclass(frozen=True)
class Update:
    old: float
    reward: float
    continuation: float
    target: float
    new: float


def fixed_policy(state):
    return HIT if state[0] < 20 else STICK


class Model:
    def __init__(self):
        self.counts = defaultdict(Counter)
        self.reward_sums = Counter()

    def observe(self, transition):
        pair = (transition.state, transition.action)
        next_state = transition.next_state
        self.counts[pair][next_state] += 1
        self.reward_sums[pair, next_state] += transition.reward

    def outcomes(self, state, action):
        pair = (state, action)
        counts = self.counts.get(pair, {})
        total = sum(counts.values())
        for next_state, count in counts.items():
            yield next_state, count, count / total, self.reward_sums[pair, next_state] / count

    def evaluate(self, states, max_sweeps, tolerance=None):
        """Yield each synchronous value table and its largest change."""
        outcomes = {state: list(self.outcomes(state, fixed_policy(state))) for state in states}
        values = {state: 0.0 for state, rows in outcomes.items() if rows}
        for _ in range(max_sweeps):
            updated = {}
            for state in values:
                updated[state] = sum(
                    probability * (reward + GAMMA * values.get(next_state, 0.0))
                    for next_state, _, probability, reward in outcomes[state]
                )
            change = max((abs(updated[s] - values[s]) for s in values), default=0.0)
            values = updated
            yield values, change
            if tolerance is not None and change <= tolerance:
                break

    def affected_states(self, states):
        """Find observed states that can reach a missing policy transition."""
        observed = {state for state in states if (state, fixed_policy(state)) in self.counts}
        affected = set()
        while True:
            previous = affected.copy()
            for state in observed:
                for next_state in self.counts[state, fixed_policy(state)]:
                    if next_state is not END and (next_state not in observed or next_state in affected):
                        affected.add(state)
            if affected == previous:
                return affected


class EveryVisitMC:
    def __init__(self):
        self.counts = Counter()
        self.return_sums = Counter()

    def observe(self, episode):
        if not episode or episode[-1].next_state is not END:
            raise ValueError("Monte Carlo needs a complete game.")
        returns = []
        total = 0.0
        for transition in reversed(episode):
            total = transition.reward + GAMMA * total
            self.counts[transition.state] += 1
            self.return_sums[transition.state] += total
            returns.append(total)
        return list(reversed(returns))

    def value(self, state):
        if self.counts[state]:
            return self.return_sums[state] / self.counts[state]
        return None


class TD:
    def __init__(self):
        self.values = {}

    def observe(self, transition):
        old = self.values.get(transition.state, 0.0)
        continuation = 0.0 if transition.next_state is END else self.values.get(transition.next_state, 0.0)
        target = transition.reward + GAMMA * continuation
        new = old + ALPHA * (target - old)
        self.values[transition.state] = new
        return Update(old, transition.reward, continuation, target, new)


def greedy_actions(values, state):
    stick = values.get((state, STICK), 0.0)
    hit = values.get((state, HIT), 0.0)
    if stick == hit:
        return ACTIONS
    return (STICK,) if stick > hit else (HIT,)


def choose_action(values, state, rng, epsilon=0.0):
    if epsilon > 0 and rng.random() < epsilon:
        return rng.choice(ACTIONS)
    best = greedy_actions(values, state)
    return best[0] if len(best) == 1 else rng.choice(best)


class QLearning:
    def __init__(self):
        self.values = {}
        self.counts = Counter()

    def observe(self, transition):
        pair = (transition.state, transition.action)
        old = self.values.get(pair, 0.0)
        continuation = 0.0
        if transition.next_state is not END:
            continuation = max(self.values.get((transition.next_state, action), 0.0) for action in ACTIONS)
        target = transition.reward + GAMMA * continuation
        new = old + ALPHA * (target - old)
        self.values[pair] = new
        self.counts[pair] += 1
        return Update(old, transition.reward, continuation, target, new)
