"""
plotting.py
===========
Visualization helpers (Bonus Option B).

Produces:
  * plot_training_curves  - episode reward, rolling success rate, epsilon
                            schedule and steps-per-episode.
  * plot_policy_heatmap   - state-value heatmap with the greedy policy drawn
                            as arrows, holes and goal annotated.
  * plot_exploration_comparison - learning curves for two exploration
                            strategies on the same axes (used by experiments.py).

All figures are written to disk; the module never opens an interactive window.

Author: Michael Fosu
Course: DSCD 614 - Reinforcement Learning (University of Ghana)
"""

import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import numpy as np


def _rolling_mean(x, window):
    """Simple trailing rolling mean used to smooth noisy per-episode series."""
    x = np.asarray(x, dtype=float)
    if len(x) < window:
        window = max(1, len(x))
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="valid")


def plot_training_curves(stats, out_path, window=500):
    """Plot the four core training diagnostics in a 2x2 grid."""
    rewards = stats["rewards"]
    success = stats["success"]
    steps = stats["steps"]
    epsilon = stats["epsilon"]
    episodes = np.arange(len(rewards))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Smoothed episode reward.
    ax = axes[0, 0]
    smooth_r = _rolling_mean(rewards, window)
    ax.plot(np.arange(len(smooth_r)), smooth_r, color="#1f77b4")
    ax.set_title(f"Episode Reward (rolling mean, window={window})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.grid(alpha=0.3)

    # Rolling success rate.
    ax = axes[0, 1]
    smooth_s = _rolling_mean(success, window)
    ax.plot(np.arange(len(smooth_s)), smooth_s, color="#2ca02c")
    ax.set_title(f"Success Rate (rolling mean, window={window})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Fraction reaching goal")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)

    # Epsilon schedule.
    ax = axes[1, 0]
    ax.plot(episodes, epsilon, color="#d62728")
    ax.set_title("Exploration Rate (epsilon) over Time")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon")
    ax.grid(alpha=0.3)

    # Smoothed steps per episode.
    ax = axes[1, 1]
    smooth_steps = _rolling_mean(steps, window)
    ax.plot(np.arange(len(smooth_steps)), smooth_steps, color="#9467bd")
    ax.set_title(f"Steps per Episode (rolling mean, window={window})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Steps")
    ax.grid(alpha=0.3)

    fig.suptitle("Q-Learning Training Diagnostics - Frozen Lake 8x8",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_policy_heatmap(env, agent, out_path):
    """Draw V(s)=max_a Q(s,a) as a heatmap with greedy-policy arrows overlaid."""
    values = agent.state_values().reshape(env.n_rows, env.n_cols)
    policy = agent.get_policy().reshape(env.n_rows, env.n_cols)

    # Arrow deltas in (dx, dy) plotting coordinates (y points downward here).
    deltas = {0: (-0.3, 0.0), 1: (0.0, 0.3), 2: (0.3, 0.0), 3: (0.0, -0.3)}

    fig, ax = plt.subplots(figsize=(7.5, 7))
    im = ax.imshow(values, cmap="viridis")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="State value V(s)")

    for r in range(env.n_rows):
        for c in range(env.n_cols):
            tile = env.desc[r, c]
            if tile == "H":
                ax.text(c, r, "H", ha="center", va="center",
                        color="white", fontsize=14, fontweight="bold")
            elif tile == "G":
                ax.text(c, r, "G", ha="center", va="center",
                        color="white", fontsize=14, fontweight="bold")
            else:
                dx, dy = deltas[int(policy[r, c])]
                ax.arrow(c, r, dx, dy, head_width=0.18, head_length=0.16,
                         fc="white", ec="white", length_includes_head=True)
                if tile == "S":
                    ax.text(c - 0.38, r - 0.38, "S", ha="center", va="center",
                            color="white", fontsize=11, fontweight="bold")

    ax.set_xticks(range(env.n_cols))
    ax.set_yticks(range(env.n_rows))
    ax.set_title("Learned Policy and State Values", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_exploration_comparison(stats_a, label_a, stats_b, label_b,
                                out_path, window=500):
    """Overlay the rolling success rate of two exploration strategies."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Rolling success rate.
    ax = axes[0]
    sa = _rolling_mean(stats_a["success"], window)
    sb = _rolling_mean(stats_b["success"], window)
    ax.plot(np.arange(len(sa)), sa, label=label_a, color="#1f77b4")
    ax.plot(np.arange(len(sb)), sb, label=label_b, color="#ff7f0e")
    ax.set_title(f"Success Rate (rolling mean, window={window})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Fraction reaching goal")
    ax.set_ylim(-0.02, 1.02)
    ax.legend()
    ax.grid(alpha=0.3)

    # Epsilon schedule.
    ax = axes[1]
    ax.plot(stats_a["epsilon"], label=label_a, color="#1f77b4")
    ax.plot(stats_b["epsilon"], label=label_b, color="#ff7f0e")
    ax.set_title("Epsilon Schedule")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.suptitle("Exploration Strategy Comparison: Pure vs Decaying "
                 "epsilon-Greedy", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
