# Ludo: from tabular Q-learning to a Deep Q-Network

An upgrade of my CEN524 (undergraduate AI) assignment, `GenesisIghomwaye_21CJ0xxxxx_CEN524.ipynb`.
The original notebook is left unchanged; all new work is in **`ludo_dqn.ipynb`**.

![Trained DQN (Red) against 3 rule-based players](ludo_dqn_game.gif)

*The trained DQN plays Red against three rule-based players, drawn with my original board code (game seed 3,000,000).*

## The problem

The original assignment trained four tabular Q-learning agents against each other at 4-player Ludo. Two things
stopped it from learning anything useful:

1. **The game had bugs**, so the agent was learning the wrong game and was often scored for moves it never chose.
2. **A Q-table cannot cope with Ludo's state space.** 16 tokens with 60 positions each, plus the dice and whose turn
   it is, give about 60¹⁶ × 6 × 4 ≈ 6.8 × 10²⁹ states. A table only learns about states it has seen *exactly*.
   After 10,000 games the table held 790,372 states, yet only **2.2%** of the states met in new games were in it.

## Bugs found in the original

| # | Bug | Effect |
|---|---|---|
| 1 | **Double dice roll**: the training loop rolled to pick the valid moves, then `env.step()` rolled again and moved with the new number | The agent chose a move for one roll while the game played another, so almost every Q-update was about the wrong move |
| 2 | **Inconsistent paths**: all players counted up to `HOME_POSITION = 58` but started on squares 0/13/26/39 | Red needed 58 steps to finish and Yellow 19; the same number meant different squares for different players |
| 3 | **Shared home columns**: positions 52–57 were the same numbers for every player | Tokens could "capture" each other inside someone else's home column |
| 4 | **No penalty for being captured**: `step()` returned a single reward for the mover only | The captured player never learned that being captured is bad |
| 5 | **No extra turn on a 6, and the dice was not in the state** | Not real Ludo, and the agent could not see the dice it was moving with |
| 6 | **+10 on every home-column move** (`new_pos >= 52`) instead of only on entering it | Rewarded shuffling inside the home column |
| 7 | **The Q-update used the next player's state** as s′ | Each agent's value estimates were based on another player's situation |
| 8 | **Games were cut off after 500 moves**, and the animation loop used the same double roll | Many training games ended with no winner, and the animation showed rolls that weren't used |
| 9 | **The learning curve summed all 4 agents' rewards** | The plotted total mostly measured how long the game lasted, not how well anyone played |

## What I changed

**Step 1: fixed the game.**
- Each token now stores its **progress along its own path**:
  - `-1`: yard
  - `0–51`: main track
  - `52–57`: its own home column
  - `58`: home

  Progress is converted to a shared board square, `(start + progress) % 52`, only for captures and drawing. Every
  player's path is now 58 steps.
- Captures happen only on the main track and never on the 8 safe squares.
- A 6 gives another turn.
- The environment rolls **once per turn**, and the state is `(16 token progresses, dice, current player)`.
- `step()` returns a reward for **every player**, so being captured costs −20.
- Rewards otherwise keep my original values: +1 move, +5 leave yard, +10 enter home column, +20 capture, +50 reach
  home, +100 win, −2 pass, −10 illegal move.
- Eight `assert` checks cover the rules: equal path lengths, capture sends a token to the yard, no captures on safe
  squares or in home columns, a 6 gives another turn, `step()` uses the roll shown in the state, and more.

**Step 2: replaced the Q-table with a DQN (PyTorch).**
- **Input:** 324 numbers, all from the learner's point of view: its tokens' positions, opponents on the track
  numbered along its own path, the dice, and the opponents' progress. It also gets 5 hints per token (can move,
  would capture, would be safe, in danger now, in danger after moving). The hints are computed from the board, so
  they add no new information, but they raised the win rate against random from 48% to 66% within the CPU time budget.
- **Network:** MLP 324 → 128 → 128 → 4, one Q-value per token.
- **DQN ingredients:** experience replay (100k moves, batches of 128), a target network refreshed every 1,000
  updates, ε-greedy exploration (ε from 1.0 to 0.05), and **action masking** so only legal tokens are ever chosen or
  used in the target.
- **Training:** one learning agent against 3 opponents, with its colour rotating every game. Games 1–5,000 are
  against random players; games 5,001–10,000 mix random and rule-based players. Training takes **11–20 minutes on a
  laptop CPU**.

**Step 3: evaluated properly.**
- 1,000 new games per matchup, with no exploration, seats rotating, and dice seeds never used in training.
- For comparison, a **fixed tabular Q-learning agent** with my original hyperparameters, trained on the same game,
  against the same opponents, for the same 10,000 games. Its table is keyed on the same input the DQN sees, so the
  only difference between the two agents is *table vs network*.
- A learning curve of **win rate** (moving average over 500 games), instead of summed reward.
- A GIF of the trained agent playing, drawn with my original `draw_board`.

All random seeds are fixed, so running the notebook twice gives identical numbers.

## Results (1,000 games each, chance = 25%, 95% margin ≈ ±3 points)

| Player | Opponents | Win rate |
|---|---|---|
| **DQN** | 3 random | **69.5%** ± 2.9 |
| **DQN** | 3 rule-based | **23.6%** ± 2.6 |
| Tabular Q-learning (fixed) | 3 random | 38.0% ± 3.0 |
| *Reference:* rule-based | 3 random | 66.4% ± 2.9 |
| *Reference:* always move the first legal token | 3 random | 38.9% ± 3.0 |
| *Reference:* random | 3 rule-based | 3.7% ± 1.2 |

The rule-based players prefer capture, then leaving the yard, then advancing the token that is furthest along.

![Learning curve](learning_curve.png)

**How to read these numbers**
- **The DQN learned to play.** It wins 69.5% against random players, a little more than the hand-written rule-based
  strategy (66.4%).
- **Against three rule-based players the DQN is close to even but not above chance** (23.6% ± 2.6 vs 25%). Those
  opponents are strong: a random player sitting with them wins only 3.7%.
- **The tabular agent learned almost nothing.** 38.0% looks better than chance, but a player that simply always moves
  its first legal token scores 38.9%. That is what the table does in an unseen state: all Q-values are 0, so it takes
  the first legal token. 97.8% of the states it met in evaluation were unseen.
- The DQN's training curve drops at game 5,000 because rule-based opponents start appearing there. It is not a sign
  of the agent getting worse.

## Running it

Requires Python with `numpy`, `matplotlib`, `torch` and `pillow`. Open `ludo_dqn.ipynb` and use **Run All**:
each cell uses names defined in the cells above it, so the cells must run from the top. The run produces
`ludo_dqn_weights.pt`, `learning_curve.png` and `ludo_dqn_game.gif`.

The first run trains the DQN, which takes about 25 minutes in total on a laptop CPU, most of it training. Later runs
load `ludo_dqn_weights.pt` instead of retraining and take about 6 minutes. Set `RETRAIN = True` in the training
cell to train from scratch; with the same seed, it produces the same weights.

On Windows with conda, the first cell sets `KMP_DUPLICATE_LIB_OK=TRUE`. This works around a known clash between
the OpenMP libraries bundled with PyTorch and with MKL-built NumPy.
