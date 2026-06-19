"""
train.py
========
Training routines for the Q-Learning agent on the Frozen Lake environment.

Running this file as a script:
  1. Performs a small hyperparameter search over the learning rate, discount
     factor and exploration schedule (Part C requirement).
  2. Retrains the agent on the best configuration found.
  3. Saves the trained Q-table, the full training statistics and the learning
     curves into ./results/ for use by evaluate.py and the report.

Author: Michael Fosu
Course: DSCD 614 - Reinforcement Learning (University of Ghana)
"""

import json
import os

import numpy as np

from environment import FrozenLakeEnv
from agent import QLearningAgent

RESULTS_DIR = "results"


# ---------------------------------------------------------------------------
# Core training loop
# ---------------------------------------------------------------------------
def train(env, agent, n_episodes=30000, max_steps=200, verbose=False, log_every=5000):
    """
    Train ``agent`` in ``env`` for ``n_episodes`` episodes.

    Each episode runs until the agent reaches a terminal tile (Goal or Hole)
    or until ``max_steps`` is exceeded (which prevents endless wandering on the
    deterministic ice).

    Returns
    -------
    stats : dict of np.ndarray
        Per-episode 'rewards', 'success' (0/1 goal reached), 'steps' and
        'epsilon' histories.
    """
    rewards = np.zeros(n_episodes, dtype=np.float64)
    success = np.zeros(n_episodes, dtype=np.int8)
    steps = np.zeros(n_episodes, dtype=np.int32)
    epsilons = np.zeros(n_episodes, dtype=np.float64)

    for ep in range(n_episodes):
        state = env.reset()
        total_reward = 0.0
        reached_goal = False

        t = 0
        for t in range(max_steps):
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward
            if done:
                reached_goal = info["tile"] == "G"
                break

        agent.decay()  # anneal epsilon once per episode

        rewards[ep] = total_reward
        success[ep] = 1 if reached_goal else 0
        steps[ep] = t + 1
        epsilons[ep] = agent.epsilon

        if verbose and (ep + 1) % log_every == 0:
            window = success[max(0, ep - log_every + 1): ep + 1].mean()
            print(f"  Episode {ep + 1:6d}/{n_episodes} | "
                  f"epsilon={agent.epsilon:6.4f} | "
                  f"rolling success rate={window:6.2%}")

    return {"rewards": rewards, "success": success, "steps": steps,
            "epsilon": epsilons}


# ---------------------------------------------------------------------------
# Part C: hyperparameter experimentation
# ---------------------------------------------------------------------------
def hyperparameter_search(n_episodes=15000, eval_window=2000, seed=42):
    """
    Sweep over a small grid of learning rates, discount factors and epsilon
    decay schedules. Performance is the mean success rate over the final
    ``eval_window`` training episodes (a proxy for the converged greedy policy).

    Returns the list of result rows and the best configuration.
    """
    learning_rates = [0.05, 0.1, 0.2]
    discount_factors = [0.95, 0.99]
    epsilon_decays = [0.9995, 0.9997]

    rows = []
    print("Running hyperparameter search "
          f"({len(learning_rates) * len(discount_factors) * len(epsilon_decays)} "
          "configurations)...")
    for alpha in learning_rates:
        for gamma in discount_factors:
            for decay in epsilon_decays:
                env = FrozenLakeEnv(seed=seed)
                agent = QLearningAgent(
                    env.n_states, env.n_actions,
                    alpha=alpha, gamma=gamma,
                    epsilon=1.0, epsilon_min=0.01, epsilon_decay=decay,
                    seed=seed,
                )
                stats = train(env, agent, n_episodes=n_episodes)
                final_sr = stats["success"][-eval_window:].mean()
                rows.append({
                    "alpha": alpha, "gamma": gamma, "epsilon_decay": decay,
                    "final_success_rate": float(final_sr),
                })
                print(f"  alpha={alpha:<5} gamma={gamma:<5} "
                      f"decay={decay:<7} -> final success rate={final_sr:6.2%}")

    best = max(rows, key=lambda r: r["final_success_rate"])
    print(f"\nBest configuration: alpha={best['alpha']}, gamma={best['gamma']}, "
          f"epsilon_decay={best['epsilon_decay']} "
          f"(final success rate={best['final_success_rate']:.2%})")
    return rows, best


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main(seed=42):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # --- 1. Hyperparameter search (Part C) -------------------------------
    rows, best = hyperparameter_search(seed=seed)
    with open(os.path.join(RESULTS_DIR, "hyperparameter_search.json"), "w") as f:
        json.dump(rows, f, indent=2)

    # --- 2. Final training run on the best configuration -----------------
    print("\nTraining final agent on the best configuration...")
    n_episodes = 30000
    env = FrozenLakeEnv(seed=seed)
    agent = QLearningAgent(
        env.n_states, env.n_actions,
        alpha=best["alpha"], gamma=best["gamma"],
        epsilon=1.0, epsilon_min=0.01, epsilon_decay=best["epsilon_decay"],
        seed=seed,
    )
    stats = train(env, agent, n_episodes=n_episodes, verbose=True)

    # --- 3. Persist artifacts -------------------------------------------
    agent.save(os.path.join(RESULTS_DIR, "q_table.npy"))
    np.savez_compressed(os.path.join(RESULTS_DIR, "training_stats.npz"), **stats)

    config = {
        "alpha": best["alpha"],
        "gamma": best["gamma"],
        "epsilon_start": 1.0,
        "epsilon_min": 0.01,
        "epsilon_decay": best["epsilon_decay"],
        "n_episodes": n_episodes,
        "max_steps": 200,
        "seed": seed,
    }
    with open(os.path.join(RESULTS_DIR, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    final_sr = stats["success"][-2000:].mean()
    print(f"\nFinal-2000-episode training success rate: {final_sr:.2%}")
    print(f"Artifacts written to ./{RESULTS_DIR}/")

    # --- 4. Learning-curve figures (Bonus Option B) ----------------------
    try:
        from plotting import plot_training_curves, plot_policy_heatmap
        plot_training_curves(stats, os.path.join(RESULTS_DIR, "training_curves.png"))
        plot_policy_heatmap(env, agent,
                            os.path.join(RESULTS_DIR, "policy_heatmap.png"))
        print("Saved training_curves.png and policy_heatmap.png")
    except Exception as exc:  # plotting is optional
        print(f"(Skipped figure generation: {exc})")

    return env, agent, stats


if __name__ == "__main__":
    main()
