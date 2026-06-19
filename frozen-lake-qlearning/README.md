# Frozen Lake from First Principles using Q-Learning

**Course:** DSCD 614 — Reinforcement Learning, University of Ghana
**Assignment 1:** Frozen Lake (8×8) solved with tabular Q-Learning, implemented
entirely from first principles — **no Gymnasium, OpenAI Gym, Stable Baselines,
or RLlib.** Only NumPy (for arrays) and Matplotlib (for plots) are used.

---

## 1. Introduction

### What is Reinforcement Learning?
Reinforcement Learning (RL) is a branch of machine learning in which an **agent**
learns to make decisions by interacting with an **environment**. At each time
step the agent observes a **state**, chooses an **action**, and receives a
scalar **reward** plus the next state. The agent has no labelled examples of the
"right" action; it must discover, through trial and error, a **policy** (a
mapping from states to actions) that maximises the expected cumulative
(discounted) reward. RL is formalised as a **Markov Decision Process (MDP)**
defined by states, actions, transition dynamics, and a reward function.

### What is Frozen Lake?
Frozen Lake is a classic grid-world benchmark. The agent must cross a frozen
lake from a **Start (S)** tile to a **Goal (G)** tile without falling into any
**Hole (H)**. **Frozen (F)** tiles are safe to stand on. This project uses the
standard 8×8 map:

```
S F F F F F F F
F F F F F F F F
F F F H F F F F
F F F H F F F F
F F F H F F F F
F H H F F F H F
F H F F H F H F
F F F H F F F G
```

Holes and the Goal are **terminal**: reaching either ends the episode.

---

## 2. Environment Design (`environment.py`)

A custom class `FrozenLakeEnv` provides `reset()`, `step(action)`, `render()`,
`get_state()` and `is_terminal()`.

- **State representation.** Single integer indices in `[0, 64)`, where the cell
  `(row, col)` maps to `state = row * 8 + col`. Helper methods convert between
  integer states and `(row, col)` coordinates.
- **Action representation.** `0 = Left`, `1 = Down`, `2 = Right`, `3 = Up`.
  Moves are clamped at the grid boundaries (walking into a wall keeps the agent
  in place).
- **Reward structure.** Standard sparse rewards: **+1** for reaching the Goal,
  **0** for falling in a Hole, **0** for any ordinary step. (Optional hole/step
  penalties are exposed as constructor arguments for experimentation but are
  off by default.)
- **Stochasticity (optional).** With `is_slippery=True`, the intended action
  succeeds with probability ⅓ and the agent slides to one of the two
  perpendicular directions otherwise (the classic "slippery ice" dynamics).

---

## 3. Q-Learning Algorithm (`agent.py`)

### Description
Q-Learning is an **off-policy, model-free, temporal-difference** control
algorithm. It learns the **action-value function** `Q(s, a)` — the expected
discounted return of taking action `a` in state `s` and acting greedily
thereafter — without ever needing a model of the environment's dynamics. The
agent stores `Q` in a table of shape `(64, 4)`.

### Update equation
After every transition `(s, a, r, s')` the table is updated **exactly** as:

```
Q(s, a) ← Q(s, a) + α [ r + γ · maxₐ' Q(s', a') − Q(s, a) ]
```

The bracketed term is the **temporal-difference (TD) error**: the gap between
the bootstrapped target `r + γ·maxₐ' Q(s', a')` and the current estimate. For a
terminal `s'`, the future term `maxₐ' Q(s', a')` is treated as 0. `α` is the
learning rate and `γ` the discount factor.

### Exploration strategy
Actions are selected with an **ε-greedy** policy: with probability `ε` a random
action is taken (exploration), otherwise the greedy action `argmaxₐ Q(s, a)` is
taken (exploitation). Ties among equal Q-values are broken randomly so an
all-zero row does not bias the agent toward action 0. `ε` is **annealed** from
`1.0` to a floor of `0.01` (multiplicative decay per episode) so the agent
explores aggressively early and exploits its knowledge late.

---

## 4. Training Procedure (`train.py`)

`train.py` first runs a small **hyperparameter search** over the learning rate,
discount factor and ε-decay (Part C), then retrains on the best configuration.

**Best configuration found (used for the final agent):**

| Hyperparameter        | Value           |
|-----------------------|-----------------|
| Learning rate α       | **0.2**         |
| Discount factor γ     | **0.99**        |
| Initial ε             | 1.0             |
| Minimum ε             | 0.01            |
| ε decay (per episode) | 0.9995          |
| Episodes              | **30,000**      |
| Max steps per episode | 200             |
| Random seed           | 42              |

Per-episode statistics recorded: episode reward, success flag (goal reached),
steps taken, and the current ε.

---

## 5. Results

### Final success rate
Evaluating the **greedy** policy over 100 episodes:

| Metric              | Value      |
|---------------------|------------|
| **Success Rate**    | **100.0%** |
| Average Reward      | 1.000      |
| Successful Runs     | 100 / 100  |
| Failures            | 0          |
| Steps to goal       | 14 (optimal) |

The optimal safe path from Start to Goal is 14 steps long (Manhattan distance),
and the learned policy achieves exactly that.

### Learned policy
(`↑ ↓ ← →` = recommended action, `H` = hole, `G` = goal)

```
↓  ↓  ↓  →  ↓  ↓  ↓  ↓
→  →  →  →  ↓  ↓  ↓  ↓
↑  ↑  ↑  H  ↓  ↓  ↓  ↓
↑  ↑  ↑  H  →  →  ↓  ↓
↑  ↑  ↑  H  ↑  →  →  ↓
↑  H  H  ←  ↑  ↑  H  ↓
↑  H  ←  ←  H  ↓  H  ↓
←  ←  ←  H  ←  →  →  G
```

Greedy path (state indices): `0 → 8 → 9 → 10 → 11 → 12 → 20 → 28 → 29 → 30 →
38 → 39 → 47 → 55 → 63`.

### Discussion of performance
The learning curves (`results/training_curves.png`) show the rolling success
rate climbing from ~0 to ~1.0, the episode reward saturating at 1.0, ε decaying
to its 0.01 floor by ~episode 9,000, and the steps-per-episode converging to 14
— the agent does not just reach the goal, it learns the **shortest safe route**.
The value heatmap (`results/policy_heatmap.png`) shows value flowing outward
from the Goal along the safe corridor, with the hole-locked bottom-left region
correctly valued near zero.

### Bonus tasks
- **(A) Stochastic transitions.** On slippery ice the same method reaches
  **89.4%** success (avg reward 0.894 over 500 episodes) versus 100% on
  deterministic ice — the agent learns a robust policy but is occasionally
  defeated by unlucky slips.
- **(B) Visualisation.** Training diagnostics and the policy/value heatmap are
  generated automatically into `results/`.
- **(C) Pure vs decaying ε-greedy.** Both reach the optimal greedy policy
  (100%), but the curves differ: constant ε = 0.10 learns fast yet plateaus at
  ~95% *training* success (its 10% noise keeps stepping into holes), while the
  decaying schedule starts slower but climbs past it to ~99% as ε vanishes —
  see `results/exploration_comparison.png`.

---

## 6. Execution Instructions

```bash
# 1. (optional) create a virtual environment
python3 -m venv venv && source venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. train: hyperparameter search + final agent + figures (writes ./results/)
python train.py

# 4. evaluate: print the learned policy and the 100-episode metrics
python evaluate.py

# 5. (bonus) slippery-ice + exploration-strategy experiments
python experiments.py

# quick environment sanity check
python environment.py
```

---

## Repository structure

```
frozen-lake-qlearning/
├── environment.py     # FrozenLakeEnv: custom grid-world (Part A)
├── agent.py           # QLearningAgent: Q-table, ε-greedy, TD update (Part B)
├── train.py           # training loop + hyperparameter search (Part C)
├── evaluate.py        # policy extraction (Part D) + evaluation (Part E)
├── plotting.py        # training/policy visualisations (Bonus B)
├── experiments.py     # slippery ice (Bonus A) + ε-strategy compare (Bonus C)
├── requirements.txt
├── README.md
├── report.pdf         # technical report
└── results/           # saved Q-table, stats, metrics and figures
```
