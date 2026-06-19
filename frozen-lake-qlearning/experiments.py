"""
experiments.py
==============
Bonus tasks for the assignment.

  * Option A - Stochastic (slippery) transitions: train and evaluate the agent
    on slippery ice where actions only succeed probabilistically, and contrast
    with the deterministic case.
  * Option C - Exploration strategy comparison: train one agent with a fixed
    (pure) epsilon-greedy policy and another with a decaying epsilon schedule,
    and compare their learning curves and final performance.

(Option B - training visualisations - is implemented in plotting.py and is
produced automatically by train.py.)

Figures and a JSON summary are written to ./results/.

Author: Michael Fosu
Course: DSCD 614 - Reinforcement Learning (University of Ghana)
"""

import json
import os

from environment import FrozenLakeEnv
from agent import QLearningAgent
from train import train
from evaluate import evaluate
from plotting import plot_exploration_comparison

RESULTS_DIR = "results"


# ---------------------------------------------------------------------------
# Bonus Option A: stochastic (slippery) transitions
# ---------------------------------------------------------------------------
def run_slippery_experiment(seed=42, n_episodes=60000):
    """
    Train on slippery ice (intended action succeeds with prob 1/3) and compare
    against the deterministic environment using the same hyperparameters.
    """
    print("\n[Bonus A] Stochastic transitions (slippery ice)")
    results = {}

    for slippery in (False, True):
        env = FrozenLakeEnv(is_slippery=slippery, seed=seed)
        # Slippery ice needs more episodes and a slower epsilon decay.
        decay = 0.99985 if slippery else 0.9997
        episodes = n_episodes if slippery else 30000
        agent = QLearningAgent(
            env.n_states, env.n_actions,
            alpha=0.1, gamma=0.99,
            epsilon=1.0, epsilon_min=0.01, epsilon_decay=decay,
            seed=seed,
        )
        train(env, agent, n_episodes=episodes)
        # Evaluate on a fresh seed so the dynamics differ from training.
        eval_env = FrozenLakeEnv(is_slippery=slippery, seed=seed + 1)
        metrics = evaluate(eval_env, agent, n_episodes=500)
        label = "slippery" if slippery else "deterministic"
        results[label] = metrics
        print(f"  {label:13s}: success rate={metrics['success_rate']:5.1f}% "
              f"avg reward={metrics['avg_reward']:.3f} "
              f"(over {metrics['n_episodes']} episodes)")

    return results


# ---------------------------------------------------------------------------
# Bonus Option C: pure vs decaying epsilon-greedy
# ---------------------------------------------------------------------------
def run_exploration_comparison(seed=42, n_episodes=30000):
    """Compare a constant-epsilon agent with a decaying-epsilon agent."""
    print("\n[Bonus C] Pure vs decaying epsilon-greedy")

    # Pure epsilon-greedy: epsilon held constant.
    env_pure = FrozenLakeEnv(seed=seed)
    agent_pure = QLearningAgent(
        env_pure.n_states, env_pure.n_actions,
        alpha=0.1, gamma=0.99,
        epsilon=0.1, decay_epsilon=False,
        seed=seed,
    )
    stats_pure = train(env_pure, agent_pure, n_episodes=n_episodes)
    metrics_pure = evaluate(env_pure, agent_pure, n_episodes=500)

    # Decaying epsilon-greedy.
    env_decay = FrozenLakeEnv(seed=seed)
    agent_decay = QLearningAgent(
        env_decay.n_states, env_decay.n_actions,
        alpha=0.1, gamma=0.99,
        epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.9997,
        decay_epsilon=True, seed=seed,
    )
    stats_decay = train(env_decay, agent_decay, n_episodes=n_episodes)
    metrics_decay = evaluate(env_decay, agent_decay, n_episodes=500)

    print(f"  pure (eps=0.10 fixed): final success rate="
          f"{metrics_pure['success_rate']:5.1f}%")
    print(f"  decaying (1.0->0.01) : final success rate="
          f"{metrics_decay['success_rate']:5.1f}%")

    plot_exploration_comparison(
        stats_pure, "Pure epsilon-greedy (0.10)",
        stats_decay, "Decaying epsilon-greedy",
        os.path.join(RESULTS_DIR, "exploration_comparison.png"),
    )
    print("  Saved exploration_comparison.png")

    return {
        "pure_epsilon_greedy": metrics_pure,
        "decaying_epsilon_greedy": metrics_decay,
    }


def main(seed=42):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary = {
        "slippery_experiment": run_slippery_experiment(seed=seed),
        "exploration_comparison": run_exploration_comparison(seed=seed),
    }
    with open(os.path.join(RESULTS_DIR, "bonus_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nBonus summary written to ./{RESULTS_DIR}/bonus_summary.json")
    return summary


if __name__ == "__main__":
    main()
