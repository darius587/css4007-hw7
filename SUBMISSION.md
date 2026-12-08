# HW7 submission — Blackjack

## AI-use declaration

I completed Parts A and B by hand. For Parts C and D, I used AI(ChatGPT) as an assistant to understand the algorithms, write Python code, fix errors, and run tests and experiments. All results come from real experiments.

## Setup and reproduction

I ran this work on Windows with Python 3.13.15, Gymnasium 1.4.0,
NumPy 2.5.5, and Matplotlib 3.11.2. All package versions are in
[requirements.txt](requirements.txt).

Run these commands from the project folder in Windows PowerShell.

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python paper_replay.py
& $python experiments.py fixed
& $python experiments.py train
& $python experiments.py evaluate
& $python -m unittest -v
```

The evaluation command reads the saved Q-tables from the training command.
All 12 automatic tests passed. [Test log](outputs/tests.txt)

In Blackjack, I see my card sum, one dealer card, and a flag for a usable
ace. I can stick (0) or hit (1). A hit takes a card. A stick lets the dealer
finish the game. The game ends when I bust or after I stick. I get +1 for
a win, −1 for a loss, and 0 for a draw. A hit that keeps the game going
gives 0. A usable ace can go from 11 to 1 to keep the sum at 21 or below.
The flag helps me tell when a hit can do this. The programs use
`Blackjack-v1` with `natural=False` and `sab=False`.
[Gymnasium Blackjack rules](https://gymnasium.farama.org/environments/toy_text/blackjack/)

## Part A — Count states and actions

- Blackjack rules and counts. [Rules](paper/photo_01.jpg), [Blackjack](paper/photo_02.jpg),
  [Blackjack and Durak](paper/photo_03.jpg)
- Durak and tic-tac-toe. [Durak](paper/photo_04.jpg), [Durak and tic-tac-toe](paper/photo_05.jpg),
  [Tic-tac-toe and Nim](paper/photo_06.jpg)
- Nim and game comparison. [Nim](paper/photo_07.jpg), [Paper comparison table](paper/photo_08.jpg),
  [Part A conclusion](paper/photo_09.jpg)

| Game | Representation | State-count formula | Type of count | Action labels | Legal actions in the example | Hidden information |
| --- | --- | --- | --- | --- | --- | --- |
| Blackjack | Player sum 12–21, dealer card 1–10, usable ace yes/no | 10 × 10 × 2 = 200 | Exact table size for these observations | 2, hit and stick | 2 in a player turn, 0 at END | Dealer's second card |
| Durak | One unordered six-card hand | C(36,6) = 1,947,792. With six known cards and one trump outside the hand, C(29,6) = 475,020 opponent hands. | Exact hand counts. A hand is one part of the full state. | 38, one for each card plus pick up and end attack | 6 on an empty table. Against 10♣ with hearts as trumps, A♣, 7♥, Q♥ or pick up (4). | Opponent's hand and stock order |
| Tic-tac-toe | 3 × 3 board with empty, X or O in each square | 3⁹ = 19,683 | Upper bound on reachable boards | 9 squares | X can play (2,1), (2,3), (3,1), (3,2), (3,3) (5). | None |
| Nim | Three labeled piles with up to 2, 3, and 4 stones | 3 × 4 × 5 = 60. With player to move, 60 × 2 = 120. | Exact encoding counts. Reachability also depends on the starting player and move order. | 9 (pile, number removed) labels | 9 at (2,3,4), 3 at (0,1,2), 0 at (0,0,0) | None |

Blackjack has 200 × 2 = 400 Q entries in the small table. The game can also
have sums below 12 and an end marker. The full state has both hands and the
game phase. For example, the player can have 10 and 8 or 9 and 9. With a
dealer 6 both give (18, 6, no usable ace), even with different hidden cards.
The learner only gets what a player can see.

In Durak the order of cards in a hand makes no difference. After 7 known
cards, there are 29 to choose from. The stock order can change future draws.
The full state stores both hands, attack and defense pairs, trump, stock,
discarded cards, game phase, and whose turn it is. The same visible table
can hide different cards and lead to different results.

In tic-tac-toe, X starts. In a legal game that is still going, equal counts
mean X moves next. If X has one more mark, O moves next. The counts and the
rule to stop at the first win rule out many boards. The board gives the
turn, so doubling the count would count extra encodings.

In Nim the moves at (2,3,4) are (1,1), (1,2), (2,1), (2,2), (2,3),
(3,1), (3,2), (3,3), and (3,4). At (0,1,2) they are (2,1), (3,1),
and (3,2). A move needs a pile and a number of stones. Without labels,
permutations such as (0,1,2) and (2,1,0) describe the same pile sizes.
Durak would need a very large Q-table because there are many hands,
positions, and actions. Tic-tac-toe also has many board encodings.
Only some action labels are legal in a given position.

## Part B — Paper calculations

The original photos were saved in commit `a5a7e6d` before the learners were
written.

- Setup and game history. [Setup](paper/photo_09.jpg), [History](paper/photo_10.jpg)
- Model-based learning. [Counts and sweep 1](paper/photo_10.jpg), [Sweep 2](paper/photo_11.jpg)
- Every-visit Monte Carlo. [Returns](paper/photo_11.jpg), [Final table](paper/photo_12.jpg)
- TD(0). [Two passes](paper/photo_12.jpg), [Final table](paper/photo_13.jpg)
- Q-learning. [Updates](paper/photo_13.jpg), [Final table](paper/photo_14.jpg)
- Method comparison and conclusion. [Comparison](paper/photo_14.jpg), [Conclusion](paper/photo_15.jpg)

The two writing errors and the full TD number are in a separate file.
[Paper corrections](paper/corrections.txt)

## Part C — Reproduce the calculations

The replay reads the four games from the supplied CSV files in order.
All tables start at zero. Discount is 1.0 and the TD and Q learning rate
is 0.1. The model uses two synchronous sweeps, Monte Carlo uses one pass,
and TD and Q-learning use two passes. The full comparison includes all
updates and uses program result minus paper result for the difference.
[Replay log](outputs/paper-replay/replay.txt), [Full comparison](outputs/paper-replay/comparison.csv)

| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | --- | --- | --- | --- | --- |
| Input | D | Dealer card | 8 | 6 | −2 | The dealer shows 6 in every game. |
| Model | B / stick → END | Fit | 2, 1, 0 | 2, 1, 0 | 0, 0, 0 | Count, probability, and mean reward. |
| Model | A | Sweep 1 and 2 | −1/3 | −1/3 | 0 | Both sweeps give the same value. |
| Monte Carlo | A | Pass 1 final | 3, −1/3 | 3, −1/3 | 0, 0 | Three visits with returns +1, −1, −1. |
| TD(0) | A | Pass 2 final | −0.14003 | −0.14003 | 0 | The replay keeps the first pass values. |
| TD(0) | B | Pass 2 final | −0.0181 | −0.0181 | 0 | The exact change inside the parentheses is −1.091. |
| Q-learning | B / stick | Pass 1, game 4, step 2, new Q | 0.01 | −0.01 | −0.02 | The paper misses the minus sign. Pass 2 uses −0.01. |
| Q-learning | A / hit | Pass 2 final | −0.13922 | −0.13922 | 0 | An untried stick has its starting value of zero. |
| Q-learning | B / stick | Pass 2 final | −0.0181 | −0.0181 | 0 | An untried hit has its starting value of zero. |

The final tables agree with the paper. C, D, and E have zero values in
this replay. The final greedy actions are stick at A, hit at B, and ties
at C, D, and E. An untried action can still look best because it starts
at zero. The four games give a small sample. The methods use it in
different ways, so their final tables can differ.

## Part D — Simulated games

### Fixed-policy value estimates

The fixed policy hits below 20 and sticks at 20 or 21. I saved 10,000 games
for each of seeds 11, 22, and 33. The three methods read the same saved
games in the same order. Each log gives the raw next observation and the
learner's next state. The learner uses END on the last move.
[Seed 11 log](outputs/fixed-policy/seed-11-transitions.csv),
[Seed 22 log](outputs/fixed-policy/seed-22-transitions.csv),
[Seed 33 log](outputs/fixed-policy/seed-33-transitions.csv)

The tables cover all three seeds after 100, 1,000, and 10,000 games.
Rows are player sums and columns are dealer cards.
[No usable ace](outputs/fixed-policy/no-usable-ace.md),
[Usable ace](outputs/fixed-policy/usable-ace.md),
[Values and visit counts CSV](outputs/fixed-policy/values.csv),
[Learned model and unobserved pairs](outputs/fixed-policy/model.csv)

A blank value in the CSV or a dash in the table means no estimate. The
model only fits pairs it sees. If a seen state leads to a missing policy
pair, the model uses zero for that next value during its sweeps and marks
all estimates that depend on it. This rule affected zero estimates here.
Every next state in a complete logged game was also seen on the next move.
The model ran from zero at each checkpoint. All nine runs reached a
change of at most 0.000001 in 5 to 12 sweeps. The limit was 10,000 sweeps.
No fixed-policy games were cut off.
[Convergence](outputs/fixed-policy/convergence.csv), [Cut-off log](outputs/fixed-policy/cutoffs.csv)

Here are four states from seed 11. Each table cell gives model / Monte Carlo /
TD (visits). The dealer card is 10 in the first two rows and 6 in the last two.

| State | 100 games | 1,000 games | 10,000 games |
| --- | --- | --- | --- |
| 16, dealer 10, no usable ace | −0.726 / −0.333 / −0.192 (3) | −0.772 / −0.781 / −0.686 (32) | −0.634 / −0.646 / −0.706 (412) |
| 20, dealer 10, no usable ace | 0.333 / 0.333 / 0.173 (6) | 0.467 / 0.467 / 0.511 (60) | 0.416 / 0.416 / 0.439 (606) |
| 12, dealer 6, usable ace | — (0) | −0.649 / −1.000 / −0.025 (1) | −0.484 / −1.000 / −0.131 (5) |
| 13, dealer 6, usable ace | — (0) | −0.366 / 0.000 / −0.002 (2) | −0.227 / −0.333 / 0.032 (9) |

At 16 the model and Monte Carlo got closer as visits grew. At 20 both
average the same final rewards because the player sticks. TD keeps a
learning rate of 0.1, so recent games can still move its estimate. At
usable-ace 12 and 13 there were very few visits. The model can share
information from later states, and Monte Carlo can change a lot after
just one new game. The assignment gives no true values for these states.

### Q-learning and baseline evaluation

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | Baseline | 1011 | 2962 | 6462 | 576 | 0 | −0.3500 |
| 11 | Q / 0.2 | 1011 | 4228 | 4882 | 890 | 0 | −0.0654 |
| 11 | Q / 0 | 1011 | 4100 | 4929 | 971 | 0 | −0.0829 |
| 22 | Baseline | 1022 | 2935 | 6481 | 584 | 0 | −0.3546 |
| 22 | Q / 0.2 | 1022 | 4220 | 4919 | 861 | 0 | −0.0699 |
| 22 | Q / 0 | 1022 | 4100 | 4975 | 925 | 0 | −0.0875 |
| 33 | Baseline | 1033 | 2950 | 6496 | 554 | 0 | −0.3546 |
| 33 | Q / 0.2 | 1033 | 4124 | 5025 | 851 | 0 | −0.0901 |
| 33 | Q / 0 | 1033 | 4098 | 4943 | 959 | 0 | −0.0845 |

Each Q run learned for 50,000 games from a new zero table, with discount
1.0 and learning rate 0.1. At epsilon 0.2, the random branch chooses hit or
stick with equal chance. At epsilon 0 only greedy choices and random ties
remain. The action generator uses the training seed. Each saved policy
and the baseline played 10,000 new games per seed with a fresh environment.
The environment seed is set on the first reset only. All three policies
start with the same evaluation seed for each group, but their actions
can use the cards in different ways. During evaluation the Q values stay
fixed. The action generator uses the evaluation seed for greedy ties.
[Evaluation summary](outputs/evaluation/summary.csv),
[Evaluation game logs](outputs/evaluation/),
[Training summary](outputs/q-learning/training-summary.csv)

### Plots and learned policies

The plot shows mean reward in each 1,000-game **training** block. It includes
the actions taken during training. The evaluation results are in the table
above. [Training plot](outputs/q-learning/training-rewards.png),
[Block data](outputs/q-learning/training-blocks.csv),
[Training game logs](outputs/q-learning/)

The tables show greedy actions, both Q-values, and the visit count for each
action. H means hit, S means stick, and S/H means a tie.
[No usable ace](outputs/q-learning/no-usable-ace.md),
[Usable ace](outputs/q-learning/usable-ace.md)

Q-tables with full values and counts by run.
[11, epsilon 0.2](outputs/q-learning/q-seed-11-eps-0.2.csv),
[11, epsilon 0](outputs/q-learning/q-seed-11-eps-0.csv),
[22, epsilon 0.2](outputs/q-learning/q-seed-22-eps-0.2.csv),
[22, epsilon 0](outputs/q-learning/q-seed-22-eps-0.csv),
[33, epsilon 0.2](outputs/q-learning/q-seed-33-eps-0.2.csv),
[33, epsilon 0](outputs/q-learning/q-seed-33-eps-0.csv)

### Explain your results

The first three methods predict the reward of the given policy. The model
learns the chances of next states and their mean rewards, then uses them
to find state values. Monte Carlo averages full returns from every visit.
TD(0) updates a state value after each move using the next state's current
value. Q-learning learns action values for hit and stick. This lets it
choose actions. Its update uses the larger of the two next action values.

At END, the model, TD, and Q-learning add zero future value. The last
reward ends the Monte Carlo return. All runs had a limit of 100 player
actions. There were no cut-offs and no games were left out. If a game is
cut off, it has no win, loss, draw, or complete Monte Carlo return.

A usable ace can make a hit safer. At 17, a ten makes a hard 17 bust.
With a usable ace, the ten can make the ace count as 1, so the sum stays
at 17. The learner can use different actions for these two states.

With epsilon 0.2, both actions were tried in all 280 visited states for
each seed. With epsilon 0, one action was still untried in 22, 23, and
15 visited states for seeds 11, 22, and 33. For seed 11, one such action
was still greedy because it had an initial value of zero. Rare states
can have small samples even when both actions were tried. Random cards
and few visits can change which action has the higher value.

Both learned policies had a higher mean reward than the baseline in all
three seed groups. Their mean rewards were still below zero. Epsilon 0.2
did better than epsilon 0 in seeds 11 and 22. In seed 33 it did worse
(−0.0901 versus −0.0845). These scores come from a limited number of games,
so more training with the same settings does not promise a better policy.
