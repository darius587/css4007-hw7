import unittest
from random import Random
from unittest.mock import Mock

from experiments import ACTION_LIMIT, play_games, summarize
from learners import END, HIT, STICK, EveryVisitMC, Model, QLearning, TD, Transition, choose_action
from paper_replay import comparison, read_histories


A, B, C = (18, 6, 0), (20, 6, 0), (17, 6, 1)


class LearnerTests(unittest.TestCase):
    def test_model_probabilities_and_mean_rewards(self):
        model = Model()
        for event in (Transition(A, HIT, 0, B), Transition(A, HIT, -1, END),
                      Transition(A, HIT, 0, B), Transition(B, STICK, 1, END),
                      Transition(B, STICK, -1, END)):
            model.observe(event)
        self.assertEqual(list(model.outcomes(A, HIT)), [(B, 2, 2/3, 0), (END, 1, 1/3, -1)])
        self.assertEqual(list(model.outcomes(B, STICK)), [(END, 2, 1, 0)])
        self.assertEqual(list(model.outcomes(B, HIT)), [])

    def test_model_is_synchronous_and_uses_fixed_policy(self):
        model = Model()
        for event in (Transition(A, HIT, 0, B), Transition(B, STICK, 1, END),
                      Transition(A, STICK, -1, END), Transition(B, HIT, -1, END)):
            model.observe(event)
        sweeps = list(model.evaluate((B, A), 10, tolerance=1e-6))
        self.assertEqual(sweeps, [({B: 1, A: 0}, 1), ({B: 1, A: 1}, 1), ({B: 1, A: 1}, 0)])

    def test_missing_successor_propagates_through_model(self):
        model = Model()
        model.observe(Transition(C, HIT, 0, A))
        model.observe(Transition(A, HIT, 0, B))
        (_, (values, _)) = model.evaluate((A, B, C), 2)
        self.assertNotIn(B, values)
        self.assertEqual(model.affected_states((A, B, C)), {A, C})

    def test_every_visit_counts_repeated_state(self):
        mc = EveryVisitMC()
        returns = mc.observe([Transition(A, HIT, -1, A), Transition(A, HIT, 1, END)])
        self.assertEqual(returns, [0, 1])
        self.assertEqual(mc.counts[A], 2)
        self.assertEqual(mc.value(A), .5)
        self.assertIsNone(mc.value(B))
        with self.assertRaises(ValueError):
            mc.observe([Transition(B, HIT, 0, A)])
        self.assertIsNone(mc.value(B))

    def test_td_online_and_terminal(self):
        td = TD()
        td.values[END] = 100.0
        self.assertEqual(td.observe(Transition(B, STICK, -1, END)).continuation, 0)
        update = td.observe(Transition(A, HIT, 0, B))
        self.assertEqual(update.continuation, -.1)
        self.assertAlmostEqual(td.values[A], -.01)

    def test_q_uses_both_actions_including_initial_zero(self):
        q = QLearning()
        q.values[END, HIT] = 100.0
        self.assertEqual(q.observe(Transition(B, STICK, -1, END)).continuation, 0)
        self.assertEqual(q.observe(Transition(A, HIT, 0, B)).continuation, 0)
        q.observe(Transition(B, HIT, 1, END))
        self.assertEqual(q.observe(Transition(A, HIT, 0, B)).continuation, .1)
        self.assertEqual(q.counts[A, HIT], 2)

    def test_seeded_ties_and_exploration(self):
        rng1, rng2 = Random(11), Random(11)
        ties1 = [choose_action({}, A, rng1) for _ in range(20)]
        ties2 = [choose_action({}, A, rng2) for _ in range(20)]
        self.assertEqual(ties1, ties2)
        self.assertEqual(set(ties1), {STICK, HIT})
        rng = Random(22)
        table = {(A, HIT): 1}
        self.assertEqual({choose_action(table, A, rng) for _ in range(20)}, {HIT})
        self.assertEqual({choose_action(table, A, rng, .2) for _ in range(100)}, {STICK, HIT})

    def test_paper_matches_except_written_corrections(self):
        states, episodes = read_histories()
        self.assertEqual(states["D"], (17, 6, 0))
        self.assertEqual([(n, len(episode)) for n, episode in episodes], [(1, 2), (2, 1), (3, 3), (4, 2)])
        rows = comparison()
        differences = [(row[0], row[1], row[2], row[5]) for row in rows
                       if any(value != "0" for value in str(row[5]).split(", "))]
        self.assertEqual(differences, [
            ("Input", "D", "Dealer card", "-2"),
            ("Q-learning", "B / stick", "Pass 1, game 4, step 2", "0, 0, 0, 0, -0.02"),
        ])


class GameTests(unittest.TestCase):
    def test_seed_once_and_convert_terminal_observation(self):
        env = Mock()
        env.reset.return_value = (A, {})
        env.step.return_value = (B, 1, True, False, {})
        games = list(play_games(lambda s: STICK, 22, 2, env))
        self.assertEqual(env.reset.call_args_list[0].kwargs, {"seed": 22})
        self.assertEqual(env.reset.call_args_list[1].kwargs, {})
        self.assertEqual(games[0], (1, [Transition(A, STICK, 1, END)], [B], ""))
        env.close.assert_called_once()

    def test_learner_updates_before_the_next_action(self):
        env = Mock()
        env.reset.return_value = (A, {})
        env.step.side_effect = [(B, 0, False, False, {}), (B, 1, True, False, {})]
        learner = QLearning()

        def policy(state):
            if state == B:
                self.assertEqual(learner.counts[A, HIT], 1)
                return STICK
            return HIT

        list(play_games(policy, 11, 1, env, observe=learner.observe))
        self.assertEqual(learner.counts[B, STICK], 1)

    def test_action_limit_and_truncation_are_not_terminal_rewards(self):
        for truncated, expected in ((False, "player_action_limit"), (True, "environment_truncation")):
            with self.subTest(truncated=truncated):
                env = Mock()
                env.reset.return_value = (A, {})
                env.step.return_value = (A, 0, False, truncated, {})
                game, episode, _, reason = next(play_games(lambda s: HIT, 11, 1, env))
                self.assertEqual(len(episode), 1 if truncated else ACTION_LIMIT)
                self.assertEqual(reason, expected)
                self.assertEqual(episode[-1].next_state, A)
                self.assertEqual(summarize([(game, len(episode), None, reason)]), (0, 0, 0, 1, None))

    def test_real_blackjack_repeats_with_same_seed(self):
        first = list(play_games(lambda state: int(state[0] < 20), 11, 30))
        second = list(play_games(lambda state: int(state[0] < 20), 11, 30))
        self.assertEqual(first, second)
        self.assertTrue(all(not reason and events[-1].next_state is END for _, events, _, reason in first))


if __name__ == "__main__":
    unittest.main()
